//! Compiled templates: everything about the template that can be prepared
//! before an image arrives.

mod grid;

use crate::bank::grid::Grid;
use crate::config::{AngleRange, CompileConfig, RotationSearch, ScaleSearch};
use crate::pixel::Pixel;
use crate::search::Match;
use crate::template::plan::TemplatePlan;
use crate::template::sampler::{LevelGeometry, Pose, TemplateSampler};
use crate::template::Template;
use crate::util::{CorrMatchError, CorrMatchResult};
use std::fmt;
use std::sync::{Arc, OnceLock};

/// The pyramid stops before the shorter template side drops below this many
/// pixels. Smaller ones match almost anything, so the true position gets lost
/// among false peaks at the coarsest level; see `tests/success_rate.rs`.
const MIN_LEVEL_SIDE: f64 = 12.0;

/// The pyramid stops when filtering has removed all but this fraction of the
/// template's contrast.
const MIN_CONTRAST_RATIO: f64 = 0.02;

/// Largest number of poses at one level.
const MAX_POSES: usize = 1 << 20;

/// Rendered poses are kept for later searches as long as a level needs less
/// memory than this for all of them.
const MAX_CACHED_BYTES_PER_LEVEL: usize = 64 << 20;

/// Angle and scale index of a pose at one level.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct PoseIndex {
    pub(crate) scale: usize,
    pub(crate) angle: usize,
}

struct Level<P> {
    geometry: LevelGeometry,
    angles: Grid,
    scales: Grid,
    /// Rendered poses, or empty if they would take too much memory.
    cache: Vec<OnceLock<Option<Arc<TemplatePlan<P>>>>>,
}

/// One searched pose parameter with its step sizes at full resolution.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PoseAxis {
    kind: AxisKind,
    pub(crate) grid_step: f64,
    pub(crate) min_step: f64,
}

#[derive(Clone, Copy, Debug)]
enum AxisKind {
    Angle(AngleRange),
    Scale { min: f64, max: f64 },
}

impl PoseAxis {
    /// Moves a pose along the axis, or returns `None` if that leaves the
    /// searched range.
    pub(crate) fn shifted(&self, pose: Pose, step: f64) -> Option<Pose> {
        match self.kind {
            AxisKind::Angle(range) => {
                let angle_deg = pose.angle_deg + step;
                range
                    .contains(angle_deg as f32, 1e-4)
                    .then_some(Pose { angle_deg, ..pose })
            }
            AxisKind::Scale { min, max } => {
                let scale = pose.scale + step;
                (min - 1e-6..=max + 1e-6)
                    .contains(&scale)
                    .then_some(Pose { scale, ..pose })
            }
        }
    }
}

/// Template prepared for matching: one rendering per pyramid level and pose.
///
/// Poses are rendered on first use and cached, so reuse a compiled template
/// across images. It can be shared between threads and matchers through an
/// [`Arc`].
pub struct CompiledTemplate<P = u8> {
    size: (usize, usize),
    rotation: Option<RotationSearch>,
    scale: Option<ScaleSearch>,
    sampler: TemplateSampler,
    levels: Vec<Level<P>>,
}

impl<P: Pixel> CompiledTemplate<P> {
    /// Prepares `template` for the poses selected by `cfg`.
    ///
    /// Returns an error if the configuration is invalid or all template pixels
    /// are equal.
    pub fn new(template: &Template<P>, cfg: &CompileConfig) -> CorrMatchResult<Self> {
        cfg.validate()?;
        let _span = trace_span!("compile_template", max_levels = cfg.max_levels).entered();
        let (width, height) = (template.width(), template.height());
        let min_scale = cfg.scale.map_or(1.0, |scale| f64::from(scale.min));
        let shorter = width.min(height) as f64 * min_scale;
        let mut max_level = 0;
        while max_level + 1 < cfg.max_levels
            && shorter / f64::from(2u32 << max_level) >= MIN_LEVEL_SIDE
        {
            max_level += 1;
        }
        // Shrinking blurs like one more pyramid level.
        let extra = usize::from(min_scale < 1.0);
        let sampler = TemplateSampler::new(template.view(), max_level + extra);

        let mut upright: Vec<TemplatePlan<P>> = Vec::with_capacity(max_level + 1);
        for level in 0..=max_level {
            let plan = sampler.plan::<P>(level, Pose::IDENTITY)?;
            let std_dev = plan.std_dev();
            match upright.first() {
                None if std_dev <= 0.0 => {
                    return Err(CorrMatchError::DegenerateTemplate {
                        reason: "zero variance",
                    });
                }
                Some(base)
                    if std_dev < P::QUANTIZATION_STD
                        || std_dev < MIN_CONTRAST_RATIO * base.std_dev() =>
                {
                    break;
                }
                _ => upright.push(plan),
            }
        }

        let coarsest = upright.len() - 1;
        let max_scale = cfg.scale.map_or(1.0, |scale| f64::from(scale.max));
        let mut levels = Vec::with_capacity(upright.len());
        for (index, upright) in upright.iter().enumerate() {
            let halvings = f64::from(1u32 << (coarsest - index));
            let angles = cfg.rotation.map_or(Grid::single(0.0), |r| {
                let step = (f64::from(r.coarse_step_deg) / halvings).max(r.min_step_deg.into());
                if r.range.is_full_turn() {
                    Grid::full_turn(step)
                } else {
                    Grid::range(r.range.min_deg.into(), r.range.max_deg.into(), step)
                }
            });
            let scales = cfg.scale.map_or(Grid::single(1.0), |s| {
                let step = (f64::from(s.coarse_step) / halvings).max(s.min_step.into());
                Grid::range(s.min.into(), s.max.into(), step)
            });
            let poses = angles
                .len()
                .checked_mul(scales.len())
                .filter(|&poses| poses <= MAX_POSES)
                .ok_or(CorrMatchError::InvalidConfig {
                    reason: "too many poses; increase the rotation or scale steps",
                })?;
            let bytes = poses as f64 * upright.memory() as f64 * max_scale * max_scale;
            let cache = if bytes <= MAX_CACHED_BYTES_PER_LEVEL as f64 {
                (0..poses).map(|_| OnceLock::new()).collect()
            } else {
                Vec::new()
            };
            levels.push(Level {
                geometry: LevelGeometry::new(width, height, index),
                angles,
                scales,
                cache,
            });
        }
        let compiled = Self {
            size: (width, height),
            rotation: cfg.rotation,
            scale: cfg.scale,
            sampler,
            levels,
        };
        // Every search starts with these.
        if !compiled.levels[coarsest].cache.is_empty() {
            for pose in compiled.poses(coarsest, None) {
                compiled.plan(coarsest, pose);
            }
        }
        Ok(compiled)
    }

    /// Returns the template width in pixels.
    pub fn width(&self) -> usize {
        self.size.0
    }

    /// Returns the template height in pixels.
    pub fn height(&self) -> usize {
        self.size.1
    }

    /// Returns the number of pyramid levels in use.
    ///
    /// This can be less than the configured maximum: the pyramid stops when the
    /// template becomes too small or loses its contrast.
    pub fn num_levels(&self) -> usize {
        self.levels.len()
    }

    /// Outline of the template at a match, in image coordinates: the outer
    /// corners of its top-left, top-right, bottom-right and bottom-left pixels.
    pub fn outline(&self, found: &Match) -> [(f32, f32); 4] {
        let half = (
            0.5 * self.size.0 as f32 * found.scale,
            0.5 * self.size.1 as f32 * found.scale,
        );
        let (sin, cos) = found.angle_deg.to_radians().sin_cos();
        [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].map(|(sx, sy)| {
            let (x, y): (f32, f32) = (sx * half.0, sy * half.1);
            (
                found.center_x + cos * x - sin * y,
                found.center_y + sin * x + cos * y,
            )
        })
    }

    pub(crate) fn geometry(&self, level: usize) -> &LevelGeometry {
        &self.levels[level].geometry
    }

    /// All poses at a level, restricted to `angles` if given. Poses up to half a
    /// step outside are included so that the range is fully covered.
    pub(crate) fn poses(&self, level: usize, angles: Option<AngleRange>) -> Vec<PoseIndex> {
        let level = &self.levels[level];
        let tolerance = 0.5 * level.angles.step() as f32 + 1e-3;
        let angles: Vec<usize> = (0..level.angles.len())
            .filter(|&i| {
                let angle = level.angles.value_at(i) as f32;
                angles.is_none_or(|range| range.contains(angle, tolerance))
            })
            .collect();
        (0..level.scales.len())
            .flat_map(|scale| angles.iter().map(move |&angle| PoseIndex { scale, angle }))
            .collect()
    }

    /// Poses at `level` next to a pose of the level above.
    pub(crate) fn finer_poses(&self, level: usize, pose: PoseIndex) -> Vec<PoseIndex> {
        let coarse = self.pose(level + 1, pose);
        let level = &self.levels[level];
        let angles = level.angles.around(coarse.angle_deg);
        let scales = level.scales.around(coarse.scale);
        scales
            .into_iter()
            .flat_map(|scale| angles.iter().map(move |&angle| PoseIndex { scale, angle }))
            .collect()
    }

    pub(crate) fn pose(&self, level: usize, index: PoseIndex) -> Pose {
        let level = &self.levels[level];
        Pose {
            angle_deg: level.angles.value_at(index.angle),
            scale: level.scales.value_at(index.scale),
        }
    }

    /// The pose parameters being searched, with `angles` as an additional limit.
    pub(crate) fn pose_axes(&self, angles: Option<AngleRange>) -> Vec<PoseAxis> {
        let level = &self.levels[0];
        let mut axes = Vec::new();
        if let Some(rotation) = &self.rotation {
            axes.push(PoseAxis {
                kind: AxisKind::Angle(angles.unwrap_or(rotation.range)),
                grid_step: level.angles.step(),
                min_step: rotation.min_step_deg.into(),
            });
        }
        if let Some(scale) = &self.scale {
            axes.push(PoseAxis {
                kind: AxisKind::Scale {
                    min: scale.min.into(),
                    max: scale.max.into(),
                },
                grid_step: level.scales.step(),
                min_step: scale.min_step.into(),
            });
        }
        // An axis with a single sample has nothing to refine.
        axes.retain(|axis| axis.grid_step > 0.0);
        axes
    }

    /// Renders any pose; `None` if it leaves no pixels or no contrast.
    pub(crate) fn render(&self, level: usize, pose: Pose) -> Option<Arc<TemplatePlan<P>>> {
        let plan = self.sampler.plan::<P>(level, pose).ok()?;
        (plan.std_dev() > 0.0).then(|| Arc::new(plan))
    }

    /// Like [`render`](Self::render) for a pose on the grid, using the cache.
    pub(crate) fn plan(&self, level: usize, index: PoseIndex) -> Option<Arc<TemplatePlan<P>>> {
        let render = || self.render(level, self.pose(level, index));
        let entry = &self.levels[level];
        match entry
            .cache
            .get(index.scale * entry.angles.len() + index.angle)
        {
            Some(slot) => slot.get_or_init(render).clone(),
            None => render(),
        }
    }
}

impl<P> fmt::Debug for CompiledTemplate<P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CompiledTemplate")
            .field("size", &self.size)
            .field("rotation", &self.rotation)
            .field("scale", &self.scale)
            .field("levels", &self.levels.len())
            .finish_non_exhaustive()
    }
}
