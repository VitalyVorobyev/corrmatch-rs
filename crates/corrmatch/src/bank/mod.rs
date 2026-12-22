//! Precomputed template assets for coarse-to-fine search.
//!
//! Compiling template assets once amortizes the cost of building pyramids and
//! rotated variants across multiple match calls. Each cached rotation stores
//! precomputed masked plans (ZNCC and SSD) for fast score evaluation.
//! Rotated templates are cached lazily per level; each angle slot is populated
//! at most once and stored in a `OnceLock` for thread-safe reuse when parallel
//! search is introduced later.

mod angles;

pub use angles::AngleGrid;

use crate::image::pyramid::{downsample_u8_2x2_box, ImagePyramid};
use crate::image::{ImageView, OwnedImage};
use crate::template::rotate::rotate_u8_bilinear_masked;
use crate::template::{
    MaskedSsdTemplatePlan, MaskedTemplatePlan, SsdTemplatePlan, Template, TemplatePlan,
};
use crate::util::{CorrMatchError, CorrMatchResult};
#[cfg(feature = "rayon")]
use rayon::prelude::*;
use std::sync::{Arc, OnceLock};

/// Shortest template side, in pixels, allowed below level 0 of the pyramid.
///
/// A smaller template is not distinctive enough to seed a coarse-to-fine
/// search: the best coarse scores are chance resemblances and the true position
/// drops out of the beam. Compilation therefore builds fewer levels than
/// `max_levels` for small templates, and the search, which never goes deeper
/// than the compiled template, follows. Level 0 is always kept.
const MIN_COARSE_SIDE_PX: usize = 8;

/// Drops the coarse levels that are too small or too flat to search.
/// `min_dim` is the smallest side the caller can use at all, level 0 included.
fn trim_unusable_levels(levels: &mut Vec<OwnedImage>, min_dim: usize) -> CorrMatchResult<()> {
    let mut last_err: Option<CorrMatchError> = None;
    loop {
        let level = match levels.last() {
            Some(level) => level,
            None => {
                return Err(last_err.unwrap_or(CorrMatchError::DegenerateTemplate {
                    reason: "zero variance",
                }));
            }
        };

        let short_side = level.width().min(level.height());
        if levels.len() > 1 && short_side < MIN_COARSE_SIDE_PX {
            levels.pop();
            continue;
        }

        if short_side < min_dim {
            levels.pop();
            last_err = Some(CorrMatchError::DegenerateTemplate {
                reason: "template too small for rotation",
            });
            continue;
        }

        match TemplatePlan::from_view(level.view()) {
            Ok(_) => return Ok(()),
            Err(err @ CorrMatchError::DegenerateTemplate { .. }) => {
                levels.pop();
                last_err = Some(err);
            }
            Err(err) => return Err(err),
        }
    }
}

fn downsample_mask(mask: &[u8], width: usize, height: usize) -> CorrMatchResult<Vec<u8>> {
    let needed = width
        .checked_mul(height)
        .ok_or(CorrMatchError::InvalidDimensions { width, height })?;
    if mask.len() < needed {
        return Err(CorrMatchError::BufferTooSmall {
            needed,
            got: mask.len(),
        });
    }
    if mask.len() > needed {
        return Err(CorrMatchError::InvalidDimensions { width, height });
    }
    if width < 2 || height < 2 {
        return Err(CorrMatchError::InvalidDimensions { width, height });
    }

    let dst_width = width / 2;
    let dst_height = height / 2;
    let dst_len = dst_width
        .checked_mul(dst_height)
        .ok_or(CorrMatchError::InvalidDimensions {
            width: dst_width,
            height: dst_height,
        })?;
    let mut dst = vec![0u8; dst_len];

    for y in 0..dst_height {
        let row0 = &mask[(y * 2) * width..(y * 2) * width + width];
        let row1 = &mask[(y * 2 + 1) * width..(y * 2 + 1) * width + width];
        for x in 0..dst_width {
            let idx = 2 * x;
            let m = row0[idx] & row0[idx + 1] & row1[idx] & row1[idx + 1];
            dst[y * dst_width + x] = if m == 0 { 0 } else { 1 };
        }
    }

    Ok(dst)
}

fn rotate_downsample_to_level(
    base: ImageView<'_, u8>,
    angle: f32,
    fill: u8,
    level: usize,
) -> CorrMatchResult<(OwnedImage, Vec<u8>)> {
    let (mut img, mut mask) = rotate_u8_bilinear_masked(base, angle, fill);
    for _ in 0..level {
        let view = img.view();
        let next_img = downsample_u8_2x2_box(view)?;
        let next_mask = downsample_mask(&mask, view.width(), view.height())?;
        img = next_img;
        mask = next_mask;
    }
    Ok((img, mask))
}

/// Configuration for compiling template assets with rotation support.
#[non_exhaustive]
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct CompileConfig {
    /// Upper bound on pyramid levels. Fewer are built when a coarser level
    /// would leave the shorter template side under 8 px.
    #[cfg_attr(feature = "schemars", schemars(range(min = 1)))]
    pub max_levels: usize,
    /// Rotation step in degrees at the coarsest pyramid level. The step halves at
    /// each finer level, down to `min_step_deg`.
    #[cfg_attr(feature = "schemars", schemars(extend("exclusiveMinimum" = 0.0, "x-unit" = "deg")))]
    pub coarse_step_deg: f32,
    /// Minimum rotation step in degrees across levels.
    #[cfg_attr(feature = "schemars", schemars(extend("exclusiveMinimum" = 0.0, "x-unit" = "deg")))]
    pub min_step_deg: f32,
    /// Fill value used for out-of-bounds rotations.
    pub fill_value: u8,
    /// Precompute all rotations for the coarsest level.
    pub precompute_coarsest: bool,
}

impl Default for CompileConfig {
    fn default() -> Self {
        Self {
            max_levels: 6,
            coarse_step_deg: 10.0,
            min_step_deg: 0.5,
            fill_value: 0,
            precompute_coarsest: true,
        }
    }
}

impl CompileConfig {
    /// Validates the configuration, returning an error if any parameter is invalid.
    pub fn validate(&self) -> CorrMatchResult<()> {
        if self.max_levels == 0 {
            return Err(CorrMatchError::InvalidConfig {
                reason: "max_levels must be at least 1",
            });
        }
        if !self.coarse_step_deg.is_finite() || self.coarse_step_deg <= 0.0 {
            return Err(CorrMatchError::InvalidConfig {
                reason: "coarse_step_deg must be a positive finite value",
            });
        }
        if !self.min_step_deg.is_finite() || self.min_step_deg <= 0.0 {
            return Err(CorrMatchError::InvalidConfig {
                reason: "min_step_deg must be a positive finite value",
            });
        }
        if self.min_step_deg > self.coarse_step_deg {
            return Err(CorrMatchError::InvalidConfig {
                reason: "min_step_deg must not exceed coarse_step_deg",
            });
        }
        Ok(())
    }
}

/// Configuration for compiling template assets without rotation support.
#[non_exhaustive]
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct CompileConfigNoRot {
    /// Upper bound on pyramid levels. Fewer are built when a coarser level
    /// would leave the shorter template side under 8 px.
    #[cfg_attr(feature = "schemars", schemars(range(min = 1)))]
    pub max_levels: usize,
}

impl Default for CompileConfigNoRot {
    fn default() -> Self {
        Self { max_levels: 6 }
    }
}

impl CompileConfigNoRot {
    /// Validates the configuration, returning an error if any parameter is invalid.
    pub fn validate(&self) -> CorrMatchResult<()> {
        if self.max_levels == 0 {
            return Err(CorrMatchError::InvalidConfig {
                reason: "max_levels must be at least 1",
            });
        }
        Ok(())
    }
}

pub(crate) struct RotatedTemplate {
    angle_deg: f32,
    zncc: MaskedTemplatePlan,
    ssd: MaskedSsdTemplatePlan,
}

impl RotatedTemplate {
    pub(crate) fn zncc_plan(&self) -> &MaskedTemplatePlan {
        &self.zncc
    }

    pub(crate) fn ssd_plan(&self) -> &MaskedSsdTemplatePlan {
        &self.ssd
    }
}

struct LevelBank {
    grid: AngleGrid,
    slots: Vec<OnceLock<RotatedTemplate>>,
}

/// Compiled template assets with rotation support (internal implementation detail).
pub(crate) struct CompiledTemplateRot {
    levels: Vec<OwnedImage>,
    banks: Vec<LevelBank>,
    unmasked_zncc: Vec<TemplatePlan>,
    unmasked_ssd: Vec<SsdTemplatePlan>,
    cfg: CompileConfig,
}

impl CompiledTemplateRot {
    /// Compiles template assets for matching with rotation support.
    pub fn compile(tpl: &Template, cfg: CompileConfig) -> CorrMatchResult<Self> {
        let _span = trace_span!(
            "compile_template",
            rotation = true,
            max_levels = cfg.max_levels
        )
        .entered();

        let pyramid = ImagePyramid::build_u8(tpl.view(), cfg.max_levels)?;
        let mut levels = pyramid.into_levels();
        trim_unusable_levels(&mut levels, 3)?;

        let mut unmasked_zncc = Vec::with_capacity(levels.len());
        let mut unmasked_ssd = Vec::with_capacity(levels.len());
        for level in levels.iter() {
            unmasked_zncc.push(TemplatePlan::from_view(level.view())?);
            unmasked_ssd.push(SsdTemplatePlan::from_view(level.view())?);
        }

        let mut banks = Vec::with_capacity(levels.len());
        let coarsest_idx = levels.len().saturating_sub(1);
        for (level_idx, _level) in levels.iter().enumerate() {
            let shift = coarsest_idx.saturating_sub(level_idx);
            let factor = (1u64.checked_shl(shift as u32).unwrap_or(u64::MAX)) as f32;
            let step = (cfg.coarse_step_deg / factor).max(cfg.min_step_deg);
            let grid = AngleGrid::full(step)?;
            let slots = (0..grid.len()).map(|_| OnceLock::new()).collect();
            banks.push(LevelBank { grid, slots });
        }

        if cfg.precompute_coarsest {
            let coarsest_idx = levels.len().saturating_sub(1);
            let base = levels.first().ok_or(CorrMatchError::IndexOutOfBounds {
                index: 0,
                len: levels.len(),
                context: "level",
            })?;
            let coarsest = levels
                .get(coarsest_idx)
                .ok_or(CorrMatchError::IndexOutOfBounds {
                    index: coarsest_idx,
                    len: levels.len(),
                    context: "level",
                })?;
            if let Some(bank) = banks.get_mut(coarsest_idx) {
                let _precompute_span =
                    trace_span!("precompute_rotations", count = bank.grid.len()).entered();

                #[cfg(feature = "rayon")]
                {
                    // Parallel precomputation of rotated templates
                    let angles: Vec<(usize, f32)> = bank.grid.iter().enumerate().collect();
                    let results: Vec<CorrMatchResult<(usize, RotatedTemplate)>> = angles
                        .into_par_iter()
                        .map(|(idx, angle)| {
                            let (rotated_img, mask) = rotate_downsample_to_level(
                                base.view(),
                                angle,
                                cfg.fill_value,
                                coarsest_idx,
                            )?;
                            debug_assert_eq!(rotated_img.width(), coarsest.width());
                            debug_assert_eq!(rotated_img.height(), coarsest.height());
                            let mask: Arc<[u8]> = Arc::from(mask);
                            let zncc_plan = MaskedTemplatePlan::from_rotated_parts(
                                rotated_img.view(),
                                mask.clone(),
                                angle,
                            )?;
                            let ssd_plan = MaskedSsdTemplatePlan::from_rotated_parts(
                                rotated_img.view(),
                                mask,
                                angle,
                            )?;
                            let rotated = RotatedTemplate {
                                angle_deg: angle,
                                zncc: zncc_plan,
                                ssd: ssd_plan,
                            };
                            Ok((idx, rotated))
                        })
                        .collect();

                    // Store results (checking for errors)
                    for result in results {
                        let (idx, rotated) = result?;
                        let _ = bank.slots[idx].set(rotated);
                    }
                }

                #[cfg(not(feature = "rayon"))]
                {
                    // Sequential precomputation
                    for (idx, angle) in bank.grid.iter().enumerate() {
                        let (rotated_img, mask) = rotate_downsample_to_level(
                            base.view(),
                            angle,
                            cfg.fill_value,
                            coarsest_idx,
                        )?;
                        debug_assert_eq!(rotated_img.width(), coarsest.width());
                        debug_assert_eq!(rotated_img.height(), coarsest.height());
                        let mask: Arc<[u8]> = Arc::from(mask);
                        let zncc_plan = MaskedTemplatePlan::from_rotated_parts(
                            rotated_img.view(),
                            mask.clone(),
                            angle,
                        )?;
                        let ssd_plan = MaskedSsdTemplatePlan::from_rotated_parts(
                            rotated_img.view(),
                            mask,
                            angle,
                        )?;
                        let rotated = RotatedTemplate {
                            angle_deg: angle,
                            zncc: zncc_plan,
                            ssd: ssd_plan,
                        };
                        let _ = bank.slots[idx].set(rotated);
                    }
                }
            }
        }

        Ok(Self {
            levels,
            banks,
            unmasked_zncc,
            unmasked_ssd,
            cfg,
        })
    }

    /// Returns the number of pyramid levels.
    pub fn num_levels(&self) -> usize {
        self.levels.len()
    }

    /// Returns the width and height for a pyramid level.
    pub fn level_size(&self, level: usize) -> Option<(usize, usize)> {
        self.levels
            .get(level)
            .map(|img| (img.width(), img.height()))
    }

    /// Returns the angle grid for a pyramid level.
    pub fn angle_grid(&self, level: usize) -> Option<&AngleGrid> {
        self.banks.get(level).map(|bank| &bank.grid)
    }

    /// Returns an unmasked ZNCC template plan for a given level.
    pub fn unmasked_zncc_plan(&self, level: usize) -> CorrMatchResult<&TemplatePlan> {
        self.unmasked_zncc
            .get(level)
            .ok_or(CorrMatchError::IndexOutOfBounds {
                index: level,
                len: self.unmasked_zncc.len(),
                context: "level",
            })
    }

    /// Returns an unmasked SSD template plan for a given level.
    pub fn unmasked_ssd_plan(&self, level: usize) -> CorrMatchResult<&SsdTemplatePlan> {
        self.unmasked_ssd
            .get(level)
            .ok_or(CorrMatchError::IndexOutOfBounds {
                index: level,
                len: self.unmasked_ssd.len(),
                context: "level",
            })
    }

    pub(crate) fn rotated(
        &self,
        level: usize,
        angle_idx: usize,
    ) -> CorrMatchResult<&RotatedTemplate> {
        let bank = self
            .banks
            .get(level)
            .ok_or(CorrMatchError::IndexOutOfBounds {
                index: level,
                len: self.banks.len(),
                context: "level",
            })?;
        let slot = bank
            .slots
            .get(angle_idx)
            .ok_or(CorrMatchError::IndexOutOfBounds {
                index: angle_idx,
                len: bank.slots.len(),
                context: "angle_idx",
            })?;
        let level_img = self
            .levels
            .get(level)
            .ok_or(CorrMatchError::IndexOutOfBounds {
                index: level,
                len: self.levels.len(),
                context: "level",
            })?;
        let angle = bank.grid.angle_at(angle_idx);
        if let Some(rotated) = slot.get() {
            debug_assert!((rotated.angle_deg - angle).abs() < 1e-6);
            debug_assert_eq!(rotated.zncc.width(), level_img.width());
            debug_assert_eq!(rotated.zncc.height(), level_img.height());
            return Ok(rotated);
        }
        let base = self
            .levels
            .first()
            .ok_or(CorrMatchError::IndexOutOfBounds {
                index: 0,
                len: self.levels.len(),
                context: "level",
            })?;
        let (rotated_img, mask) =
            rotate_downsample_to_level(base.view(), angle, self.cfg.fill_value, level)?;
        debug_assert_eq!(rotated_img.width(), level_img.width());
        debug_assert_eq!(rotated_img.height(), level_img.height());
        let mask: Arc<[u8]> = Arc::from(mask);
        let zncc_plan =
            MaskedTemplatePlan::from_rotated_parts(rotated_img.view(), mask.clone(), angle)?;
        let ssd_plan = MaskedSsdTemplatePlan::from_rotated_parts(rotated_img.view(), mask, angle)?;
        let rotated = RotatedTemplate {
            angle_deg: angle,
            zncc: zncc_plan,
            ssd: ssd_plan,
        };
        let _ = slot.set(rotated);
        Ok(slot.get().expect("rotated template should be initialized"))
    }
}

/// Compiled template assets without rotation support.
pub(crate) struct CompiledTemplateNoRot {
    levels: Vec<OwnedImage>,
    unmasked_zncc: Vec<TemplatePlan>,
    unmasked_ssd: Vec<SsdTemplatePlan>,
}

impl CompiledTemplateNoRot {
    /// Compiles template assets without rotation support.
    pub fn compile(tpl: &Template, cfg: CompileConfigNoRot) -> CorrMatchResult<Self> {
        cfg.validate()?;
        let _span = trace_span!(
            "compile_template",
            rotation = false,
            max_levels = cfg.max_levels
        )
        .entered();

        let pyramid = ImagePyramid::build_u8(tpl.view(), cfg.max_levels)?;
        let mut levels = pyramid.into_levels();
        trim_unusable_levels(&mut levels, 1)?;

        let mut unmasked_zncc = Vec::with_capacity(levels.len());
        let mut unmasked_ssd = Vec::with_capacity(levels.len());
        for level in levels.iter() {
            unmasked_zncc.push(TemplatePlan::from_view(level.view())?);
            unmasked_ssd.push(SsdTemplatePlan::from_view(level.view())?);
        }

        Ok(Self {
            levels,
            unmasked_zncc,
            unmasked_ssd,
        })
    }

    /// Returns the number of pyramid levels.
    pub fn num_levels(&self) -> usize {
        self.levels.len()
    }

    /// Returns the width and height for a pyramid level.
    pub fn level_size(&self, level: usize) -> Option<(usize, usize)> {
        self.levels
            .get(level)
            .map(|img| (img.width(), img.height()))
    }

    /// Returns an unmasked ZNCC template plan for a given level.
    pub fn unmasked_zncc_plan(&self, level: usize) -> CorrMatchResult<&TemplatePlan> {
        self.unmasked_zncc
            .get(level)
            .ok_or(CorrMatchError::IndexOutOfBounds {
                index: level,
                len: self.unmasked_zncc.len(),
                context: "level",
            })
    }

    /// Returns an unmasked SSD template plan for a given level.
    pub fn unmasked_ssd_plan(&self, level: usize) -> CorrMatchResult<&SsdTemplatePlan> {
        self.unmasked_ssd
            .get(level)
            .ok_or(CorrMatchError::IndexOutOfBounds {
                index: level,
                len: self.unmasked_ssd.len(),
                context: "level",
            })
    }
}

/// Private enum holding the actual compiled assets.
enum CompiledTemplateKind {
    Rotated(CompiledTemplateRot),
    Unrotated(CompiledTemplateNoRot),
}

/// Compiled template assets for rotated or unrotated matching.
///
/// This type is opaque — the internal representation (rotated vs. unrotated)
/// is an implementation detail. Use `Template::compile` /
/// `CompiledTemplate::compile_rotated` when rotation search is required, or
/// `CompiledTemplate::compile_unrotated` for the fast translation-only path.
pub struct CompiledTemplate {
    kind: CompiledTemplateKind,
}

impl CompiledTemplate {
    /// Compiles rotation-enabled template assets.
    pub fn compile_rotated(tpl: &Template, cfg: CompileConfig) -> CorrMatchResult<Self> {
        Ok(Self {
            kind: CompiledTemplateKind::Rotated(CompiledTemplateRot::compile(tpl, cfg)?),
        })
    }

    /// Compiles rotation-disabled template assets.
    pub fn compile_unrotated(tpl: &Template, cfg: CompileConfigNoRot) -> CorrMatchResult<Self> {
        Ok(Self {
            kind: CompiledTemplateKind::Unrotated(CompiledTemplateNoRot::compile(tpl, cfg)?),
        })
    }

    /// Returns `true` if this template was compiled with rotation support.
    pub fn is_rotated(&self) -> bool {
        matches!(self.kind, CompiledTemplateKind::Rotated(_))
    }

    /// Returns the number of pyramid levels.
    pub fn num_levels(&self) -> usize {
        match &self.kind {
            CompiledTemplateKind::Rotated(rot) => rot.num_levels(),
            CompiledTemplateKind::Unrotated(unrot) => unrot.num_levels(),
        }
    }

    /// Returns the width and height for a pyramid level.
    pub fn level_size(&self, level: usize) -> Option<(usize, usize)> {
        match &self.kind {
            CompiledTemplateKind::Rotated(rot) => rot.level_size(level),
            CompiledTemplateKind::Unrotated(unrot) => unrot.level_size(level),
        }
    }

    /// Returns the angle grid for a pyramid level.
    pub fn angle_grid(&self, level: usize) -> Option<&AngleGrid> {
        match &self.kind {
            CompiledTemplateKind::Rotated(rot) => rot.angle_grid(level),
            CompiledTemplateKind::Unrotated(_) => None,
        }
    }

    /// Returns an unmasked ZNCC template plan for a given level.
    pub fn unmasked_zncc_plan(&self, level: usize) -> CorrMatchResult<&TemplatePlan> {
        match &self.kind {
            CompiledTemplateKind::Rotated(rot) => rot.unmasked_zncc_plan(level),
            CompiledTemplateKind::Unrotated(unrot) => unrot.unmasked_zncc_plan(level),
        }
    }

    /// Returns an unmasked SSD template plan for a given level.
    pub fn unmasked_ssd_plan(&self, level: usize) -> CorrMatchResult<&SsdTemplatePlan> {
        match &self.kind {
            CompiledTemplateKind::Rotated(rot) => rot.unmasked_ssd_plan(level),
            CompiledTemplateKind::Unrotated(unrot) => unrot.unmasked_ssd_plan(level),
        }
    }

    /// Returns the rotated template entry for a given level and angle.
    pub(crate) fn rotated(
        &self,
        level: usize,
        angle_idx: usize,
    ) -> CorrMatchResult<&RotatedTemplate> {
        match &self.kind {
            CompiledTemplateKind::Rotated(rot) => rot.rotated(level, angle_idx),
            CompiledTemplateKind::Unrotated(_) => Err(CorrMatchError::RotationUnavailable {
                reason: "compiled without rotation support",
            }),
        }
    }

    /// Returns a masked ZNCC template plan for a given level and angle.
    pub fn rotated_zncc_plan(
        &self,
        level: usize,
        angle_idx: usize,
    ) -> CorrMatchResult<&MaskedTemplatePlan> {
        Ok(self.rotated(level, angle_idx)?.zncc_plan())
    }

    /// Returns a masked SSD template plan for a given level and angle.
    pub fn rotated_ssd_plan(
        &self,
        level: usize,
        angle_idx: usize,
    ) -> CorrMatchResult<&MaskedSsdTemplatePlan> {
        Ok(self.rotated(level, angle_idx)?.ssd_plan())
    }
}
