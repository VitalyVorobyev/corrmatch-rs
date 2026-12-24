//! Finds a grayscale template in an image: position, and optionally rotation and
//! scale, to a fraction of a pixel.
//!
//! The search runs from coarse to fine on an image pyramid and scores candidates
//! with ZNCC or SSD. It needs no GPU and no extra libraries, and its results
//! are [reproducible](#determinism).
//!
//! ```
//! use corrmatch::{CompileConfig, ImageView, MatchConfig, Matcher, RotationSearch, Template};
//!
//! # fn main() -> corrmatch::CorrMatchResult<()> {
//! # let (width, height) = (160, 120);
//! # let pixels: Vec<u8> = (0..width * height)
//! #     .map(|i| {
//! #         let (x, y) = ((i % width) as f32, (i / width) as f32);
//! #         let blob = |cx: f32, cy: f32, r: f32| (-((x - cx).powi(2) + (y - cy).powi(2)) / (r * r)).exp();
//! #         (40.0 + 150.0 * blob(70.0, 50.0, 9.0) + 90.0 * blob(88.0, 58.0, 6.0) + 70.0 * blob(64.0, 68.0, 5.0)) as u8
//! #     })
//! #     .collect();
//! // Any row-major buffer of u8, u16 or f32 pixels will do.
//! let image = ImageView::from_slice(&pixels, width, height)?;
//!
//! // Prepare the template once; reuse it for every image.
//! let template = Template::from_view(image.roi(48, 30, 56, 52)?)?;
//! let compiled = template.compile(&CompileConfig::default().with_rotation(RotationSearch::default()))?;
//! let matcher = Matcher::new(compiled, MatchConfig::default().with_min_score(0.8))?;
//!
//! let found = matcher.best_match(image)?.expect("the template is in the image");
//! assert!((found.x - 48.0).abs() < 0.1 && (found.y - 30.0).abs() < 0.1);
//! assert!(found.angle_deg.abs() < 0.5);
//! assert!(found.score > 0.99);
//! # Ok(())
//! # }
//! ```
//!
//! # Overview
//! - [`Template`] owns the pixels to look for.
//! - [`CompileConfig`] selects the poses to search: position only by default,
//!   plus [`RotationSearch`] and [`ScaleSearch`].
//! - [`CompiledTemplate`] holds the template rendered for each pyramid level and
//!   pose. Share it between matchers and threads through an `Arc`.
//! - [`MatchConfig`] holds everything that may change per search: metric, score
//!   threshold, image region, threading.
//! - [`Matcher`] finds the [best match](Matcher::best_match) or
//!   [several](Matcher::top_matches).
//!
//! # Conventions
//! - Pixel centres have integer coordinates. A [`Match`] reports the template
//!   centre and the top-left corner the template would have without rotation.
//! - Positive angles turn +x towards +y, which is clockwise on screen.
//! - Higher scores are better: see [`Metric`].
//! - The whole template must lie inside the image to be found.
//!
//! # Determinism
//! `u8` and `u16` sums are exact integers, and `f32` sums are always added in
//! the same order. On one machine, neither the number of threads nor the `simd`
//! feature affects the results. Rotated and scaled templates are rendered with
//! the sine, cosine and logarithm of the platform, whose last digit can differ
//! elsewhere.
//!
//! # Feature flags
//! None is enabled by default.
//! - `rayon`: enables [`MatchConfig::parallel`].
//! - `simd`: picks code compiled for the CPU's vector extensions at run time.
//!   Useful on x86-64, whose baseline has only SSE2.
//! - `image-io`: file loading in the `io` module.
//! - `serde`: `Serialize` and `Deserialize` for configurations and results.
//! - `schemars`: `JsonSchema` for the same types; implies `serde`.
//! - `tracing`: spans and events for each search stage.
//!
//! [`lowlevel`] offers masked scoring and scanning for custom pipelines. It is as
//! stable as the rest of the API.

#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

// Macros must be defined before modules that use them
#[macro_use]
mod trace;

mod bank;
mod config;
mod image;
mod kernel;
pub mod lowlevel;
mod pixel;
mod search;
mod template;
mod util;

pub use bank::CompiledTemplate;
pub use config::{AngleRange, CompileConfig, MatchConfig, Region, RotationSearch, ScaleSearch};
pub use image::{ImageView, OwnedImage};
pub use kernel::Metric;
pub use pixel::Pixel;
pub use search::{Match, Matcher};
pub use template::Template;
pub use util::{CorrMatchError, CorrMatchResult};

/// Loading images from files, with the feature `image-io`.
///
/// If you already have an image of the `image` crate, no conversion is needed:
/// pass its buffer to [`ImageView::from_slice`].
#[cfg(feature = "image-io")]
pub mod io {
    pub use crate::image::io::{load_gray16_image, load_gray_image};
}

// Compiles the examples in the README.
#[cfg(doctest)]
#[doc = include_str!("../../../README.md")]
struct Readme;
