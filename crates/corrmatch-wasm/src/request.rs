//! Request parsing, validation and matching, free of any JavaScript types.

use corrmatch::{
    CompileConfig, CompileConfigNoRot, CompiledTemplate, CorrMatchError, ImageView, Match,
    MatchConfig, Matcher, RotationMode, Template,
};
use serde::{Deserialize, Serialize};

// Safety limits of the browser build. They are not tuning: they keep a request
// from exhausting the WASM heap or looping forever, which would trap the module
// instead of raising a catchable error.

/// Largest accepted `top_k`.
pub const MAX_TOP_K: usize = 256;
/// Largest accepted `match.beam_width`.
pub const MAX_BEAM_WIDTH: usize = 1024;
/// Largest accepted `match.per_angle_topk`.
pub const MAX_PER_ANGLE_TOPK: usize = 4096;
/// Largest accepted `match.angle_half_range_steps`.
pub const MAX_ANGLE_HALF_RANGE_STEPS: usize = 64;
/// Smallest accepted rotation step in degrees.
pub const MIN_ANGLE_STEP_DEG: f32 = 0.1;
/// Largest accepted rotation step in degrees.
pub const MAX_ANGLE_STEP_DEG: f32 = 360.0;
/// Largest number of template pixels summed over all rotations of the level
/// that is searched exhaustively.
pub const MAX_COARSE_BANK_PIXELS: u64 = 1 << 24;

/// Everything a match request can configure.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(default, deny_unknown_fields)]
pub struct MatchRequestConfig {
    /// Template preparation. With rotation disabled only `max_levels` is used.
    pub compile: CompileConfig,
    /// Search settings.
    #[serde(rename = "match")]
    pub matching: MatchConfig,
    /// Largest number of matches to return, best first.
    #[cfg_attr(feature = "schemars", schemars(range(min = 1)))]
    pub top_k: usize,
}

impl Default for MatchRequestConfig {
    fn default() -> Self {
        Self {
            compile: CompileConfig::default(),
            matching: MatchConfig::default(),
            top_k: 1,
        }
    }
}

/// One match as returned to JavaScript.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MatchRecord {
    /// Left edge of the unrotated template placement, in pixels.
    pub x: f32,
    /// Top edge of the unrotated template placement, in pixels.
    pub y: f32,
    /// Template centre, pixel-centre coordinates.
    pub center_x: f32,
    /// Template centre, pixel-centre coordinates.
    pub center_y: f32,
    /// Clockwise rotation about the centre, in degrees.
    pub angle_deg: f32,
    /// ZNCC score, or negative sum of squared differences for SSD.
    pub score: f32,
}

impl MatchRecord {
    fn new(found: Match, template_width: usize, template_height: usize) -> Self {
        Self {
            x: found.x,
            y: found.y,
            center_x: found.x + (template_width as f32 - 1.0) * 0.5,
            center_y: found.y + (template_height as f32 - 1.0) * 0.5,
            angle_deg: found.angle_deg,
            score: found.score,
        }
    }
}

/// Result document of a match request.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MatchResponse {
    /// Matches in descending score order; empty when nothing passes `min_score`.
    pub matches: Vec<MatchRecord>,
    /// Width of the template that was searched for.
    pub template_width: usize,
    /// Height of the template that was searched for.
    pub template_height: usize,
}

/// The default [`MatchRequestConfig`] as JSON.
pub fn default_config_json() -> Result<String, String> {
    serde_json::to_string(&MatchRequestConfig::default())
        .map_err(|e| format!("cannot serialize config: {e}"))
}

/// Parses and validates a request configuration.
pub fn parse_config(json: &str) -> Result<MatchRequestConfig, String> {
    let config: MatchRequestConfig =
        serde_json::from_str(json).map_err(|e| format!("invalid config: {e}"))?;
    validate(&config)?;
    Ok(config)
}

fn check_range(name: &str, value: usize, min: usize, max: usize) -> Result<(), String> {
    if value < min || value > max {
        return Err(format!(
            "invalid config: {name} must be between {min} and {max}, got {value}"
        ));
    }
    Ok(())
}

fn check_step(name: &str, value: f32) -> Result<(), String> {
    if !(MIN_ANGLE_STEP_DEG..=MAX_ANGLE_STEP_DEG).contains(&value) {
        return Err(format!(
            "invalid config: {name} must be between {MIN_ANGLE_STEP_DEG} and \
             {MAX_ANGLE_STEP_DEG} degrees, got {value}"
        ));
    }
    Ok(())
}

fn validate(config: &MatchRequestConfig) -> Result<(), String> {
    let matching = &config.matching;
    if matching.parallel {
        return Err(
            "invalid config: match.parallel is not supported in the WebAssembly build \
             (it has no threads); set it to false"
                .to_string(),
        );
    }
    config.compile.validate().map_err(|e| e.to_string())?;
    matching.validate().map_err(|e| e.to_string())?;
    check_step("compile.coarse_step_deg", config.compile.coarse_step_deg)?;
    check_step("compile.min_step_deg", config.compile.min_step_deg)?;
    check_range("top_k", config.top_k, 1, MAX_TOP_K)?;
    check_range("match.beam_width", matching.beam_width, 1, MAX_BEAM_WIDTH)?;
    check_range(
        "match.per_angle_topk",
        matching.per_angle_topk,
        1,
        MAX_PER_ANGLE_TOPK,
    )?;
    check_range(
        "match.angle_half_range_steps",
        matching.angle_half_range_steps,
        0,
        MAX_ANGLE_HALF_RANGE_STEPS,
    )
}

fn check_buffer(name: &str, data: &[u8], width: usize, height: usize) -> Result<(), String> {
    if width == 0 || height == 0 {
        return Err(format!(
            "{name}: width and height must be > 0, got {width}x{height}"
        ));
    }
    let expected = width
        .checked_mul(height)
        .ok_or_else(|| format!("{name}: {width}x{height} is too large"))?;
    if data.len() != expected {
        return Err(format!(
            "{name}: expected {expected} bytes for {width}x{height} grayscale, got {}",
            data.len()
        ));
    }
    Ok(())
}

/// Rejects rotation searches whose exhaustively scanned bank would not fit in
/// the WASM heap (small `max_levels` or `max_image_levels` with a large template).
fn check_bank_size(
    config: &MatchRequestConfig,
    width: usize,
    height: usize,
    template_width: usize,
    template_height: usize,
) -> Result<(), String> {
    // Pyramid depth, as the library builds it: halve while the level stays
    // at least `min_dim` wide and high.
    let depth = |w: usize, h: usize, max_levels: usize, min_dim: usize| {
        let mut levels = 1usize;
        while levels < max_levels && (w >> levels) >= min_dim && (h >> levels) >= min_dim {
            levels += 1;
        }
        levels
    };
    let template_levels = depth(
        template_width,
        template_height,
        config.compile.max_levels,
        3,
    );
    let searched = depth(width, height, config.matching.max_image_levels, 1).min(template_levels);
    let shift = u32::try_from(template_levels - searched).unwrap_or(u32::MAX);
    let factor = 1u64.checked_shl(shift).unwrap_or(u64::MAX) as f32;
    let step = (config.compile.coarse_step_deg / factor).max(config.compile.min_step_deg);
    let angles = (360.0 / step).ceil() as u64;
    let level = searched - 1;
    let pixels = (template_width >> level) as u64 * (template_height >> level) as u64;
    if angles.saturating_mul(pixels) > MAX_COARSE_BANK_PIXELS {
        return Err(format!(
            "rotation search too large: {angles} rotations of a {}x{} template level; \
             raise compile.max_levels / match.max_image_levels, increase \
             compile.coarse_step_deg or use a smaller template",
            template_width >> level,
            template_height >> level
        ));
    }
    Ok(())
}

fn run(
    image: ImageView<'_, u8>,
    template: Vec<u8>,
    template_width: usize,
    template_height: usize,
    config: &MatchRequestConfig,
) -> Result<MatchResponse, String> {
    let (width, height) = (image.width(), image.height());
    if template_width > width || template_height > height {
        return Err(format!(
            "template {template_width}x{template_height} is larger than the image {width}x{height}"
        ));
    }
    let describe = |e: CorrMatchError| e.to_string();
    let template = Template::new(template, template_width, template_height).map_err(describe)?;
    let compiled = match config.matching.rotation {
        RotationMode::Disabled => {
            let mut compile = CompileConfigNoRot::default();
            compile.max_levels = config.compile.max_levels;
            CompiledTemplate::compile_unrotated(&template, compile)
        }
        // `RotationMode` is non-exhaustive; every other mode searches angles.
        _ => {
            check_bank_size(config, width, height, template_width, template_height)?;
            CompiledTemplate::compile_rotated(&template, config.compile.clone())
        }
    }
    .map_err(describe)?;

    let matcher = Matcher::new(compiled).with_config(config.matching.clone());
    let found = match matcher.match_image_topk(image, config.top_k) {
        Ok(found) => found,
        // Nothing passed `min_score`, or the image has no textured window.
        Err(CorrMatchError::NoCandidates { .. }) => Vec::new(),
        Err(e) => return Err(describe(e)),
    };

    Ok(MatchResponse {
        matches: found
            .into_iter()
            .map(|m| MatchRecord::new(m, template_width, template_height))
            .collect(),
        template_width,
        template_height,
    })
}

fn respond(response: &MatchResponse) -> Result<String, String> {
    serde_json::to_string(response).map_err(|e| format!("cannot serialize result: {e}"))
}

/// Matches a separate template buffer against the image.
pub fn match_template(
    image: &[u8],
    width: usize,
    height: usize,
    template: &[u8],
    template_width: usize,
    template_height: usize,
    config_json: &str,
) -> Result<String, String> {
    let config = parse_config(config_json)?;
    check_buffer("image", image, width, height)?;
    check_buffer("template", template, template_width, template_height)?;
    let view = ImageView::from_slice(image, width, height).map_err(|e| e.to_string())?;
    respond(&run(
        view,
        template.to_vec(),
        template_width,
        template_height,
        &config,
    )?)
}

/// Converts `[x, y, width, height]` to integers inside a `width` x `height` image.
fn check_region(region: [f64; 4], width: usize, height: usize) -> Result<[usize; 4], String> {
    let [x, y, w, h] = region;
    let describe = format!("region x={x} y={y} width={w} height={h}");
    if region
        .iter()
        .any(|v| !v.is_finite() || v.fract() != 0.0 || *v < 0.0)
    {
        return Err(format!("{describe}: values must be non-negative integers"));
    }
    if w < 1.0 || h < 1.0 {
        return Err(format!("{describe}: width and height must be > 0"));
    }
    if x + w > width as f64 || y + h > height as f64 {
        return Err(format!(
            "{describe} does not lie inside the {width}x{height} image"
        ));
    }
    Ok([x as usize, y as usize, w as usize, h as usize])
}

/// Matches a region of the image against the whole image.
pub fn match_region(
    image: &[u8],
    width: usize,
    height: usize,
    region: [f64; 4],
    config_json: &str,
) -> Result<String, String> {
    let config = parse_config(config_json)?;
    check_buffer("image", image, width, height)?;
    let [x, y, w, h] = check_region(region, width, height)?;
    let template: Vec<u8> = image
        .chunks_exact(width)
        .skip(y)
        .take(h)
        .flat_map(|row| &row[x..x + w])
        .copied()
        .collect();
    let view = ImageView::from_slice(image, width, height).map_err(|e| e.to_string())?;
    respond(&run(view, template, w, h, &config)?)
}
