//! Request parsing, validation and matching, free of any JavaScript types.

use corrmatch::{CompileConfig, ImageView, Match, MatchConfig, Matcher, Template};
use serde::{Deserialize, Serialize};

// Safety limits of the browser build. They are not tuning: they keep a request
// from blocking the page for minutes.

/// Largest accepted `top_k`.
pub const MAX_TOP_K: usize = 256;
/// Largest accepted `match.beam_width`.
pub const MAX_BEAM_WIDTH: usize = 1024;
/// Smallest accepted rotation step in degrees.
pub const MIN_ANGLE_STEP_DEG: f32 = 0.1;
/// Smallest accepted scale step.
pub const MIN_SCALE_STEP: f32 = 0.001;

/// Everything a match request can configure.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(default, deny_unknown_fields)]
pub struct MatchRequestConfig {
    /// Template preparation and the poses to search.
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

/// Result document of a match request.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MatchResponse {
    /// Matches in descending score order; empty when nothing is found.
    pub matches: Vec<Match>,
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

fn check_step(name: &str, value: f32, min: f32) -> Result<(), String> {
    if value < min {
        return Err(format!(
            "invalid config: {name} must be at least {min}, got {value}"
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
    // The coarse steps are at least as large.
    if let Some(rotation) = &config.compile.rotation {
        let name = "compile.rotation.min_step_deg";
        check_step(name, rotation.min_step_deg, MIN_ANGLE_STEP_DEG)?;
    }
    if let Some(scale) = &config.compile.scale {
        check_step("compile.scale.min_step", scale.min_step, MIN_SCALE_STEP)?;
    }
    check_range("top_k", config.top_k, 1, MAX_TOP_K)?;
    check_range("match.beam_width", matching.beam_width, 1, MAX_BEAM_WIDTH)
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

fn run(
    image: ImageView<'_, u8>,
    template: ImageView<'_, u8>,
    config: &MatchRequestConfig,
) -> Result<MatchResponse, String> {
    if template.width() > image.width() || template.height() > image.height() {
        return Err(format!(
            "template {}x{} is larger than the image {}x{}",
            template.width(),
            template.height(),
            image.width(),
            image.height()
        ));
    }
    let matches = Template::from_view(template)
        .and_then(|template| template.compile(&config.compile))
        .and_then(|compiled| Matcher::new(compiled, config.matching.clone()))
        .and_then(|matcher| matcher.top_matches(image, config.top_k))
        .map_err(|e| e.to_string())?;
    Ok(MatchResponse {
        matches,
        template_width: template.width(),
        template_height: template.height(),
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
    let template = ImageView::from_slice(template, template_width, template_height)
        .map_err(|e| e.to_string())?;
    respond(&run(view, template, &config)?)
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
    let view = ImageView::from_slice(image, width, height).map_err(|e| e.to_string())?;
    let template = view.roi(x, y, w, h).map_err(|e| e.to_string())?;
    respond(&run(view, template, &config)?)
}
