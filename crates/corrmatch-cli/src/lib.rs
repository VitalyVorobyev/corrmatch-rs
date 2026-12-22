//! Configuration and execution of the `corrmatch-cli` tool.

use corrmatch::io::load_gray_image;
use corrmatch::{
    CompileConfig, CorrMatchError, CorrMatchResult, Match, MatchConfig, Matcher, Template,
};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// One matching job.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Config {
    /// Image to search (PNG or JPEG; converted to 8-bit grayscale).
    pub image_path: PathBuf,
    /// Template to look for (PNG or JPEG; converted to 8-bit grayscale).
    pub template_path: PathBuf,
    /// Where to write the result; standard output if absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_path: Option<PathBuf>,
    /// Largest number of matches to return, best first.
    #[serde(default = "default_top_k")]
    #[cfg_attr(feature = "schemars", schemars(range(min = 1)))]
    pub top_k: usize,
    /// Template preparation and the poses to search.
    #[serde(default)]
    pub compile: CompileConfig,
    /// Search settings.
    #[serde(default, rename = "match")]
    pub matching: MatchConfig,
}

fn default_top_k() -> usize {
    1
}

/// Result of a matching job.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Output {
    /// Matches, best first; empty if nothing was found.
    pub matches: Vec<Match>,
    /// Template width in pixels.
    pub template_width: usize,
    /// Template height in pixels.
    pub template_height: usize,
}

/// Loads the images and runs the search.
pub fn run(config: &Config) -> CorrMatchResult<Output> {
    if config.top_k == 0 {
        return Err(CorrMatchError::InvalidConfig {
            reason: "top_k must be at least 1",
        });
    }
    let template = Template::from_view(load(&config.template_path)?.view())?;
    let matcher = Matcher::new(template.compile(&config.compile)?, config.matching.clone())?;
    let image = load(&config.image_path)?;
    Ok(Output {
        matches: matcher.top_matches(image.view(), config.top_k)?,
        template_width: template.width(),
        template_height: template.height(),
    })
}

fn load(path: &Path) -> CorrMatchResult<corrmatch::OwnedImage> {
    load_gray_image(path).map_err(|error| CorrMatchError::ImageIo {
        reason: format!("{}: {error}", path.display()),
    })
}
