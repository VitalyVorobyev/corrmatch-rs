//! Search strategies for locating template matches.
//!
//! The scan module provides baseline scalar ZNCC evaluation helpers.

mod coarse;
mod refine;
pub(crate) mod scan;

use crate::bank::CompiledTemplate;
use crate::image::integral::IntegralImages;
use crate::image::pyramid::ImagePyramid;
use crate::search::coarse::{
    coarse_search_level, coarse_search_level_unmasked, coarse_search_level_unmasked_zncc_integral,
};
#[cfg(feature = "rayon")]
use crate::search::coarse::{coarse_search_level_par, coarse_search_level_unmasked_par};
use crate::search::refine::{
    refine_final_match, refine_final_match_unmasked, refine_to_finer_level_batch,
    refine_to_finer_level_unmasked, refine_to_finer_level_unmasked_zncc_integral, Candidate,
};
#[cfg(feature = "rayon")]
use crate::search::refine::{refine_to_finer_level_par, refine_to_finer_level_unmasked_par};
use crate::util::{CorrMatchError, CorrMatchResult};
use crate::ImageView;
use std::sync::Arc;

/// Matching metric selector.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Metric {
    /// Zero-mean normalized cross-correlation (higher is better, roughly [-1, 1]).
    Zncc,
    /// Sum of squared differences (reported as negative SSE, higher is better).
    Ssd,
}

/// Controls whether rotation is searched.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum RotationMode {
    /// Skip rotation and use the unmasked fast path.
    Disabled,
    /// Enable rotation search using masked kernels.
    Enabled,
}

/// Configuration for the coarse-to-fine matcher pipeline.
#[non_exhaustive]
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct MatchConfig {
    /// Matching metric to use.
    pub metric: Metric,
    /// Whether rotation search is enabled.
    pub rotation: RotationMode,
    /// Enables parallel search when the `rayon` feature is available.
    ///
    /// Without the `rayon` feature, `true` is rejected with
    /// [`CorrMatchError::ParallelUnavailable`].
    pub parallel: bool,
    /// Upper bound on pyramid levels to search. The search never goes deeper
    /// than the compiled template, whose shorter side stays at least 8 px.
    #[cfg_attr(feature = "schemars", schemars(range(min = 1)))]
    pub max_image_levels: usize,
    /// Beam width kept per level after merge and NMS.
    #[cfg_attr(feature = "schemars", schemars(range(min = 1)))]
    pub beam_width: usize,
    /// Top-M peaks kept per angle (a single angle when rotation is disabled).
    #[cfg_attr(feature = "schemars", schemars(range(min = 1)))]
    pub per_angle_topk: usize,
    /// Spatial NMS radius in pixels for the current level.
    #[cfg_attr(feature = "schemars", schemars(extend("x-unit" = "px")))]
    pub nms_radius: usize,
    /// Refinement ROI radius in pixels for the current level.
    #[cfg_attr(feature = "schemars", schemars(extend("x-unit" = "px")))]
    pub roi_radius: usize,
    /// Angle neighborhood half-range in multiples of the grid step.
    ///
    /// Ignored when rotation is disabled.
    pub angle_half_range_steps: usize,
    /// Minimum variance for image patches.
    ///
    /// Ignored for SSD.
    #[cfg_attr(feature = "schemars", schemars(range(min = 0.0)))]
    pub min_var_i: f32,
    /// Minimum score, applied at every pyramid level; `null` in JSON
    /// (`NEG_INFINITY`) disables it.
    #[cfg_attr(feature = "serde", serde(with = "min_score_serde"))]
    #[cfg_attr(feature = "schemars", schemars(with = "Option<f32>"))]
    pub min_score: f32,
}

/// JSON has no infinity, so the default `min_score` (`NEG_INFINITY`, meaning
/// "no threshold") is written as `null` and read back from `null`.
#[cfg(feature = "serde")]
mod min_score_serde {
    use serde::{Deserialize, Deserializer, Serializer};

    pub(super) fn serialize<S: Serializer>(value: &f32, serializer: S) -> Result<S::Ok, S::Error> {
        if *value == f32::NEG_INFINITY {
            serializer.serialize_none()
        } else {
            serializer.serialize_f32(*value)
        }
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<f32, D::Error> {
        Ok(Option::<f32>::deserialize(deserializer)?.unwrap_or(f32::NEG_INFINITY))
    }
}

impl Default for MatchConfig {
    fn default() -> Self {
        Self {
            metric: Metric::Zncc,
            rotation: RotationMode::Disabled,
            parallel: false,
            max_image_levels: 6,
            beam_width: 8,
            per_angle_topk: 3,
            nms_radius: 6,
            roi_radius: 8,
            angle_half_range_steps: 1,
            min_var_i: 1e-8,
            min_score: f32::NEG_INFINITY,
        }
    }
}

impl MatchConfig {
    /// Validates the configuration, returning an error if any parameter is invalid.
    pub fn validate(&self) -> CorrMatchResult<()> {
        if self.beam_width == 0 {
            return Err(CorrMatchError::InvalidConfig {
                reason: "beam_width must be at least 1",
            });
        }
        if self.per_angle_topk == 0 {
            return Err(CorrMatchError::InvalidConfig {
                reason: "per_angle_topk must be at least 1",
            });
        }
        if self.max_image_levels == 0 {
            return Err(CorrMatchError::InvalidConfig {
                reason: "max_image_levels must be at least 1",
            });
        }
        if !self.min_var_i.is_finite() || self.min_var_i < 0.0 {
            return Err(CorrMatchError::InvalidConfig {
                reason: "min_var_i must be a non-negative finite value",
            });
        }
        if !self.min_score.is_finite() && self.min_score != f32::NEG_INFINITY {
            return Err(CorrMatchError::InvalidConfig {
                reason: "min_score must be finite or NEG_INFINITY",
            });
        }
        #[cfg(not(feature = "rayon"))]
        if self.parallel {
            return Err(CorrMatchError::ParallelUnavailable);
        }
        Ok(())
    }

    pub(crate) fn use_parallel(&self) -> bool {
        self.parallel && cfg!(feature = "rayon")
    }
}

/// Match result for the finest pyramid level.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct Match {
    /// Refined top-left x coordinate of the template placement (level 0).
    pub x: f32,
    /// Refined top-left y coordinate of the template placement (level 0).
    pub y: f32,
    /// Estimated rotation angle in degrees.
    pub angle_deg: f32,
    /// Score for the chosen metric (ZNCC in [-1, 1], SSD as negative SSE).
    pub score: f32,
}

/// Matcher that runs coarse-to-fine search using a compiled template.
pub struct Matcher {
    compiled: Arc<CompiledTemplate>,
    cfg: MatchConfig,
}

impl Matcher {
    /// Creates a matcher with default configuration.
    ///
    /// Ownership of the compiled template is transferred. Use
    /// [`Matcher::from_arc`] to share a compiled template across multiple
    /// matchers without recompiling.
    pub fn new(compiled: CompiledTemplate) -> Self {
        Self {
            compiled: Arc::new(compiled),
            cfg: MatchConfig::default(),
        }
    }

    /// Creates a matcher from a shared compiled template.
    ///
    /// Cloning the `Arc` is cheap; the compiled template assets are not
    /// duplicated. This allows constructing multiple matchers with different
    /// [`MatchConfig`]s from a single compiled template.
    pub fn from_arc(compiled: Arc<CompiledTemplate>) -> Self {
        Self {
            compiled,
            cfg: MatchConfig::default(),
        }
    }

    /// Replaces the matcher configuration.
    ///
    /// Use `try_with_config` for validation of the configuration.
    pub fn with_config(mut self, cfg: MatchConfig) -> Self {
        self.cfg = cfg;
        self
    }

    /// Replaces the matcher configuration with validation.
    ///
    /// Returns an error if the configuration is invalid.
    pub fn try_with_config(mut self, cfg: MatchConfig) -> CorrMatchResult<Self> {
        cfg.validate()?;
        self.cfg = cfg;
        Ok(self)
    }

    /// Matches a template against an image and returns the best candidate.
    ///
    /// When rotation is disabled, angle-related settings are ignored.
    pub fn match_image(&self, image: ImageView<'_, u8>) -> CorrMatchResult<Match> {
        let _span = trace_span!(
            "match_image",
            width = image.width(),
            height = image.height()
        )
        .entered();

        self.cfg.validate()?;
        let seeds = self.match_candidates(image)?;
        let best = seeds[0];
        let refined = match self.cfg.rotation {
            RotationMode::Enabled => refine_final_match(image, &self.compiled, 0, best, &self.cfg),
            RotationMode::Disabled => {
                refine_final_match_unmasked(image, &self.compiled, 0, best, &self.cfg)
            }
        };
        Ok(refined.unwrap_or(Match {
            x: best.x as f32,
            y: best.y as f32,
            angle_deg: best.angle_deg,
            score: best.score,
        }))
    }

    /// Matches a template against an image and returns up to `k` best candidates.
    ///
    /// Results are returned in descending score order and include the same
    /// refinement steps as `match_image`.
    pub fn match_image_topk(
        &self,
        image: ImageView<'_, u8>,
        k: usize,
    ) -> CorrMatchResult<Vec<Match>> {
        self.cfg.validate()?;
        if k == 0 {
            return Ok(Vec::new());
        }

        // For top-k queries, we may need to keep more coarse candidates than the
        // default config provides, otherwise the early TopK buffer can be
        // dominated by a single broad peak and miss other true instances.
        let search_cfg = self.cfg_for_topk(k);
        let seeds = self.match_candidates_with_cfg(image, &search_cfg)?;

        let mut out = Vec::with_capacity(seeds.len());
        for cand in seeds {
            let refined = match search_cfg.rotation {
                RotationMode::Enabled => {
                    refine_final_match(image, &self.compiled, 0, cand, &search_cfg)
                }
                RotationMode::Disabled => {
                    refine_final_match_unmasked(image, &self.compiled, 0, cand, &search_cfg)
                }
            };
            out.push(refined.unwrap_or(Match {
                x: cand.x as f32,
                y: cand.y as f32,
                angle_deg: cand.angle_deg,
                score: cand.score,
            }));
        }

        out.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        if out.len() > k {
            out.truncate(k);
        }
        Ok(out)
    }

    fn match_candidates(&self, image: ImageView<'_, u8>) -> CorrMatchResult<Vec<Candidate>> {
        self.match_candidates_with_cfg(image, &self.cfg)
    }

    fn cfg_for_topk(&self, k: usize) -> MatchConfig {
        if k <= 1 {
            return self.cfg.clone();
        }

        let mut cfg = self.cfg.clone();
        cfg.beam_width = cfg.beam_width.max(k);

        // Oversample top-k per angle so that after NMS we still retain multiple
        // distinct peaks. Rotation-disabled uses a single angle, so we can be
        // more aggressive without blowing up work across angles.
        let oversample = match cfg.rotation {
            RotationMode::Disabled => 8,
            RotationMode::Enabled => 4,
        };
        cfg.per_angle_topk = cfg
            .per_angle_topk
            .max(cfg.beam_width.saturating_mul(oversample));
        cfg
    }

    fn match_candidates_with_cfg(
        &self,
        image: ImageView<'_, u8>,
        cfg: &MatchConfig,
    ) -> CorrMatchResult<Vec<Candidate>> {
        if !self.compiled.is_rotated() && cfg.rotation == RotationMode::Enabled {
            return Err(CorrMatchError::RotationUnavailable {
                reason: "rotation enabled but template compiled without angle banks",
            });
        }

        let use_parallel = cfg.use_parallel();
        let pyramid = ImagePyramid::build_u8(image, cfg.max_image_levels)?;
        let num_levels = pyramid.levels().len().min(self.compiled.num_levels());

        let _span = trace_span!(
            "coarse_to_fine",
            levels = num_levels,
            parallel = use_parallel
        )
        .entered();
        if num_levels == 0 {
            return Err(CorrMatchError::InvalidDimensions {
                width: image.width(),
                height: image.height(),
            });
        }

        let use_integral =
            !use_parallel && cfg.rotation == RotationMode::Disabled && cfg.metric == Metric::Zncc;
        let integrals = if use_integral {
            let mut out = Vec::with_capacity(num_levels);
            for level in 0..num_levels {
                let view = pyramid
                    .level(level)
                    .ok_or(CorrMatchError::IndexOutOfBounds {
                        index: level,
                        len: pyramid.levels().len(),
                        context: "image level",
                    })?;
                out.push(IntegralImages::from_u8(view)?);
            }
            Some(out)
        } else {
            None
        };

        let coarsest = num_levels - 1;
        let coarse_view = pyramid
            .level(coarsest)
            .ok_or(CorrMatchError::IndexOutOfBounds {
                index: coarsest,
                len: pyramid.levels().len(),
                context: "image level",
            })?;
        let mut seeds = match cfg.rotation {
            RotationMode::Enabled => {
                if use_parallel {
                    #[cfg(feature = "rayon")]
                    {
                        coarse_search_level_par(coarse_view, &self.compiled, coarsest, cfg)?
                    }
                    #[cfg(not(feature = "rayon"))]
                    {
                        coarse_search_level(coarse_view, &self.compiled, coarsest, cfg)?
                    }
                } else {
                    coarse_search_level(coarse_view, &self.compiled, coarsest, cfg)?
                }
            }
            RotationMode::Disabled => {
                if use_parallel {
                    #[cfg(feature = "rayon")]
                    {
                        coarse_search_level_unmasked_par(
                            coarse_view,
                            &self.compiled,
                            coarsest,
                            cfg,
                        )?
                    }
                    #[cfg(not(feature = "rayon"))]
                    {
                        coarse_search_level_unmasked(coarse_view, &self.compiled, coarsest, cfg)?
                    }
                } else if use_integral {
                    let integrals = integrals
                        .as_ref()
                        .expect("integrals built for unmasked ZNCC");
                    coarse_search_level_unmasked_zncc_integral(
                        coarse_view,
                        &self.compiled,
                        coarsest,
                        cfg,
                        &integrals[coarsest],
                    )?
                } else {
                    coarse_search_level_unmasked(coarse_view, &self.compiled, coarsest, cfg)?
                }
            }
        };
        if seeds.is_empty() {
            return Err(CorrMatchError::NoCandidates {
                reason: "no coarse candidates",
            });
        }

        for level in (0..coarsest).rev() {
            let level_view = pyramid
                .level(level)
                .ok_or(CorrMatchError::IndexOutOfBounds {
                    index: level,
                    len: pyramid.levels().len(),
                    context: "image level",
                })?;
            seeds = match cfg.rotation {
                RotationMode::Enabled => {
                    if use_parallel {
                        #[cfg(feature = "rayon")]
                        {
                            refine_to_finer_level_par(
                                level_view,
                                &self.compiled,
                                level,
                                &seeds,
                                cfg,
                            )?
                        }
                        #[cfg(not(feature = "rayon"))]
                        {
                            // Use batch processing for cache locality in sequential mode
                            refine_to_finer_level_batch(
                                level_view,
                                &self.compiled,
                                level,
                                &seeds,
                                cfg,
                            )?
                        }
                    } else {
                        // Use batch processing for cache locality
                        refine_to_finer_level_batch(level_view, &self.compiled, level, &seeds, cfg)?
                    }
                }
                RotationMode::Disabled => {
                    if use_parallel {
                        #[cfg(feature = "rayon")]
                        {
                            refine_to_finer_level_unmasked_par(
                                level_view,
                                &self.compiled,
                                level,
                                &seeds,
                                cfg,
                            )?
                        }
                        #[cfg(not(feature = "rayon"))]
                        {
                            refine_to_finer_level_unmasked(
                                level_view,
                                &self.compiled,
                                level,
                                &seeds,
                                cfg,
                            )?
                        }
                    } else if use_integral {
                        let integrals = integrals
                            .as_ref()
                            .expect("integrals built for unmasked ZNCC");
                        refine_to_finer_level_unmasked_zncc_integral(
                            level_view,
                            &self.compiled,
                            level,
                            &seeds,
                            cfg,
                            &integrals[level],
                        )?
                    } else {
                        refine_to_finer_level_unmasked(
                            level_view,
                            &self.compiled,
                            level,
                            &seeds,
                            cfg,
                        )?
                    }
                }
            };
            if seeds.is_empty() {
                return Err(CorrMatchError::NoCandidates {
                    reason: "no candidates after refinement",
                });
            }
        }

        Ok(seeds)
    }
}
