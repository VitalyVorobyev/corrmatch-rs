//! Configuration of template compilation and matching.

use crate::kernel::Metric;
use crate::util::math::wrap_deg;
use crate::util::{CorrMatchError, CorrMatchResult};

fn invalid(reason: &'static str) -> CorrMatchError {
    CorrMatchError::InvalidConfig { reason }
}

fn require(condition: bool, reason: &'static str) -> CorrMatchResult<()> {
    condition.then_some(()).ok_or_else(|| invalid(reason))
}

/// Generates builder methods that set one field each.
macro_rules! setters {
    ($($name:ident($field:ident: $ty:ty)),* $(,)?) => {
        $(
            #[doc = concat!("Sets [`", stringify!($field), "`](Self::", stringify!($field), ").")]
            #[must_use]
            pub fn $name(mut self, $field: $ty) -> Self {
                self.$field = $field.into();
                self
            }
        )*
    };
}

/// How a template is prepared, and which poses are searched.
///
/// The default searches over position only.
///
/// ```
/// use corrmatch::{CompileConfig, RotationSearch, ScaleSearch};
///
/// let translation_only = CompileConfig::default();
/// let any_rotation = CompileConfig::default().with_rotation(RotationSearch::default());
/// let tilted_and_scaled = CompileConfig::default()
///     .with_rotation(RotationSearch::between(-15.0, 15.0))
///     .with_scale(ScaleSearch::between(0.9, 1.1));
/// ```
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct CompileConfig {
    /// Upper bound on pyramid levels. Fewer are used if the template would
    /// become smaller than 12 pixels or lose its contrast.
    #[cfg_attr(feature = "schemars", schemars(range(min = 1)))]
    pub max_levels: usize,
    /// Rotations to search; `None` for upright templates only.
    pub rotation: Option<RotationSearch>,
    /// Scales to search; `None` for the original size only.
    pub scale: Option<ScaleSearch>,
}

impl Default for CompileConfig {
    fn default() -> Self {
        Self {
            max_levels: 6,
            rotation: None,
            scale: None,
        }
    }
}

impl CompileConfig {
    setters! {
        with_max_levels(max_levels: usize),
        with_rotation(rotation: RotationSearch),
        with_scale(scale: ScaleSearch),
    }

    /// Checks all parameters.
    pub fn validate(&self) -> CorrMatchResult<()> {
        require(self.max_levels >= 1, "max_levels must be at least 1")?;
        if let Some(rotation) = &self.rotation {
            rotation.validate()?;
        }
        if let Some(scale) = &self.scale {
            scale.validate()?;
        }
        Ok(())
    }
}

/// Range and resolution of the rotation search.
///
/// Angles are in degrees; positive angles turn +x towards +y, which is
/// clockwise on screen. The default covers the full turn.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct RotationSearch {
    /// Angles to search.
    pub range: AngleRange,
    /// Step at the coarsest pyramid level; halved at each finer level.
    #[cfg_attr(feature = "schemars", schemars(extend("exclusiveMinimum" = 0.0, "x-unit" = "deg")))]
    pub coarse_step_deg: f32,
    /// Smallest step. The result is interpolated between steps.
    #[cfg_attr(feature = "schemars", schemars(extend("exclusiveMinimum" = 0.0, "x-unit" = "deg")))]
    pub min_step_deg: f32,
}

impl Default for RotationSearch {
    fn default() -> Self {
        Self {
            range: AngleRange::FULL_TURN,
            coarse_step_deg: 10.0,
            min_step_deg: 0.5,
        }
    }
}

impl RotationSearch {
    /// Searches from `min_deg` to `max_deg` with default steps.
    pub fn between(min_deg: f32, max_deg: f32) -> Self {
        Self {
            range: AngleRange::new(min_deg, max_deg),
            ..Self::default()
        }
    }

    setters! {
        with_coarse_step_deg(coarse_step_deg: f32),
        with_min_step_deg(min_step_deg: f32),
    }

    fn validate(&self) -> CorrMatchResult<()> {
        self.range.validate()?;
        require(
            self.coarse_step_deg.is_finite() && self.min_step_deg.is_finite(),
            "rotation steps must be finite",
        )?;
        require(self.min_step_deg > 0.0, "min_step_deg must be positive")?;
        require(
            self.min_step_deg <= self.coarse_step_deg,
            "min_step_deg must not exceed coarse_step_deg",
        )
    }
}

/// Closed interval of angles in degrees.
///
/// The interval may cross ±180°, for example from 170 to 190. A span of 360 or
/// more is a full turn.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct AngleRange {
    /// First angle.
    #[cfg_attr(feature = "schemars", schemars(extend("x-unit" = "deg")))]
    pub min_deg: f32,
    /// Last angle, not less than `min_deg`.
    #[cfg_attr(feature = "schemars", schemars(extend("x-unit" = "deg")))]
    pub max_deg: f32,
}

impl AngleRange {
    /// Every angle.
    pub const FULL_TURN: Self = Self::new(-180.0, 180.0);

    /// Creates a range; it is validated when used.
    pub const fn new(min_deg: f32, max_deg: f32) -> Self {
        Self { min_deg, max_deg }
    }

    pub(crate) fn is_full_turn(&self) -> bool {
        self.max_deg - self.min_deg >= 360.0
    }

    /// Whether `angle_deg` is at most `tolerance` outside the range.
    pub(crate) fn contains(&self, angle_deg: f32, tolerance: f32) -> bool {
        let half_span = 0.5 * (self.max_deg - self.min_deg);
        let centre = self.min_deg + half_span;
        self.is_full_turn() || wrap_deg(angle_deg - centre).abs() <= half_span + tolerance
    }

    /// The angle in the range that is nearest to `angle_deg`.
    pub(crate) fn clamp(&self, angle_deg: f64) -> f64 {
        if self.contains(angle_deg as f32, 0.0) {
            return angle_deg;
        }
        let (min, max) = (f64::from(self.min_deg), f64::from(self.max_deg));
        let centre = 0.5 * (min + max);
        if wrap_deg((angle_deg - centre) as f32) < 0.0 {
            min
        } else {
            max
        }
    }

    fn validate(&self) -> CorrMatchResult<()> {
        // Beyond this, `f32` angles become too coarse to be useful.
        let limit = 1080.0;
        require(
            self.min_deg.abs() <= limit && self.max_deg.abs() <= limit,
            "angle range must be finite and within ±1080 degrees",
        )?;
        require(
            self.min_deg <= self.max_deg,
            "min_deg must not exceed max_deg",
        )
    }
}

/// Range and resolution of the scale search. A scale of 2 finds objects twice
/// the size of the template.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct ScaleSearch {
    /// Smallest scale, at least 0.5.
    #[cfg_attr(feature = "schemars", schemars(range(min = 0.5, max = 2.0)))]
    pub min: f32,
    /// Largest scale, at most 2.
    #[cfg_attr(feature = "schemars", schemars(range(min = 0.5, max = 2.0)))]
    pub max: f32,
    /// Step at the coarsest pyramid level; halved at each finer level.
    #[cfg_attr(feature = "schemars", schemars(extend("exclusiveMinimum" = 0.0)))]
    pub coarse_step: f32,
    /// Smallest step. The result is interpolated between steps.
    #[cfg_attr(feature = "schemars", schemars(extend("exclusiveMinimum" = 0.0)))]
    pub min_step: f32,
}

impl Default for ScaleSearch {
    fn default() -> Self {
        Self {
            min: 0.8,
            max: 1.2,
            coarse_step: 0.1,
            min_step: 0.01,
        }
    }
}

impl ScaleSearch {
    /// Searches from `min` to `max` with default steps.
    pub fn between(min: f32, max: f32) -> Self {
        Self {
            min,
            max,
            ..Self::default()
        }
    }

    setters! {
        with_coarse_step(coarse_step: f32),
        with_min_step(min_step: f32),
    }

    fn validate(&self) -> CorrMatchResult<()> {
        require(
            self.min >= 0.5 && self.min <= self.max && self.max <= 2.0,
            "scale range must satisfy 0.5 <= min <= max <= 2",
        )?;
        require(
            self.coarse_step.is_finite() && self.min_step > 0.0,
            "scale steps must be positive and finite",
        )?;
        require(
            self.min_step <= self.coarse_step,
            "scale min_step must not exceed coarse_step",
        )
    }
}

/// Rectangle in image pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct Region {
    /// Left column.
    pub x: usize,
    /// Top row.
    pub y: usize,
    /// Width in pixels.
    #[cfg_attr(feature = "schemars", schemars(range(min = 1)))]
    pub width: usize,
    /// Height in pixels.
    #[cfg_attr(feature = "schemars", schemars(range(min = 1)))]
    pub height: usize,
}

impl Region {
    /// Creates a region with its top-left corner at `(x, y)`.
    pub const fn new(x: usize, y: usize, width: usize, height: usize) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }
}

/// How images are searched.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct MatchConfig {
    /// Matching metric.
    pub metric: Metric,
    /// Uses all cores. Results are identical either way.
    ///
    /// Rejected with [`CorrMatchError::ParallelUnavailable`] unless the `rayon`
    /// feature is enabled.
    pub parallel: bool,
    /// Matches scoring below this are dropped. Applied to the full-resolution
    /// score only, so it does not affect the coarse search.
    pub min_score: Option<f32>,
    /// Image windows whose grey-level variance is not above this value are
    /// skipped. Raise it to ignore flat, noisy background. ZNCC only.
    #[cfg_attr(feature = "schemars", schemars(range(min = 0.0)))]
    pub min_variance: f32,
    /// Matches at most this far apart, along both axes, are the same object:
    /// the better one is kept. `None` means a quarter of the shorter template
    /// side.
    #[cfg_attr(feature = "schemars", schemars(extend("x-unit" = "px")))]
    pub min_distance: Option<usize>,
    /// Search only this part of the image. Matches lie completely inside it.
    pub region: Option<Region>,
    /// Search only these angles, out of those the template was compiled for.
    pub angles: Option<AngleRange>,
    /// Candidates followed from one pyramid level to the next. The coarsest
    /// level, where scores are least reliable, passes on four times as many.
    #[cfg_attr(feature = "schemars", schemars(range(min = 1)))]
    pub beam_width: usize,
    /// How far, in pixels of the finer level, to search around a candidate.
    #[cfg_attr(feature = "schemars", schemars(range(min = 1), extend("x-unit" = "px")))]
    pub roi_radius: usize,
    /// Fits the position, angle and scale of every returned match to the pixels.
    ///
    /// Without it they come from parabolas through neighbouring scores, which
    /// takes less time and is less accurate. That is enough if the caller refines
    /// the matches itself: the position is then within half a pixel of the best
    /// scoring one. Scores are the same either way.
    pub least_squares: bool,
}

impl Default for MatchConfig {
    fn default() -> Self {
        Self {
            metric: Metric::Zncc,
            parallel: false,
            min_score: None,
            min_variance: 1e-8,
            min_distance: None,
            region: None,
            angles: None,
            beam_width: 8,
            roi_radius: 4,
            least_squares: true,
        }
    }
}

impl MatchConfig {
    setters! {
        with_metric(metric: Metric),
        with_parallel(parallel: bool),
        with_min_score(min_score: f32),
        with_min_variance(min_variance: f32),
        with_min_distance(min_distance: usize),
        with_region(region: Region),
        with_angles(angles: AngleRange),
        with_beam_width(beam_width: usize),
        with_roi_radius(roi_radius: usize),
        with_least_squares(least_squares: bool),
    }

    /// Checks all parameters.
    pub fn validate(&self) -> CorrMatchResult<()> {
        require(self.beam_width >= 1, "beam_width must be at least 1")?;
        require(self.roi_radius >= 1, "roi_radius must be at least 1")?;
        require(
            self.min_variance.is_finite() && self.min_variance >= 0.0,
            "min_variance must be finite and not negative",
        )?;
        require(
            self.min_score.is_none_or(f32::is_finite),
            "min_score must be finite",
        )?;
        if let Some(angles) = &self.angles {
            angles.validate()?;
        }
        if self.parallel && !cfg!(feature = "rayon") {
            return Err(CorrMatchError::ParallelUnavailable);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_may_cross_the_half_turn() {
        let range = AngleRange::new(170.0, 190.0);
        assert!(range.contains(-175.0, 0.0));
        assert!(range.contains(180.0, 0.0));
        assert!(!range.contains(165.0, 1.0));
        assert!(range.contains(169.5, 1.0));
        assert!(!range.contains(0.0, 0.0));
        assert!(AngleRange::FULL_TURN.contains(77.0, 0.0));
    }

    #[test]
    fn angles_are_clamped_to_the_nearer_limit() {
        let range = AngleRange::new(170.0, 190.0);
        assert_eq!(range.clamp(-175.0), -175.0);
        assert_eq!(range.clamp(-169.0), 190.0);
        assert_eq!(range.clamp(165.0), 170.0);
        assert_eq!(AngleRange::new(5.0, 5.0).clamp(7.0), 5.0);
        assert_eq!(AngleRange::FULL_TURN.clamp(-200.0), -200.0);
    }

    #[test]
    fn bad_values_are_rejected() {
        let rotation = RotationSearch::default();
        for bad in [
            rotation.with_min_step_deg(0.0),
            rotation.with_min_step_deg(f32::NAN),
            rotation.with_coarse_step_deg(0.1),
            rotation.with_coarse_step_deg(f32::INFINITY),
            RotationSearch::between(10.0, -10.0),
            RotationSearch::between(f32::NAN, 10.0),
        ] {
            let cfg = CompileConfig::default().with_rotation(bad);
            assert!(cfg.validate().is_err(), "{bad:?}");
        }
        for bad in [
            ScaleSearch::between(0.4, 1.0),
            ScaleSearch::between(1.2, 1.1),
            ScaleSearch::between(1.0, f32::NAN),
            ScaleSearch::default().with_min_step(0.0),
            ScaleSearch::default().with_min_step(0.2),
        ] {
            let cfg = CompileConfig::default().with_scale(bad);
            assert!(cfg.validate().is_err(), "{bad:?}");
        }
        assert!(CompileConfig::default()
            .with_max_levels(0)
            .validate()
            .is_err());
        let cfg = MatchConfig::default;
        assert!(cfg().validate().is_ok());
        assert!(cfg().with_beam_width(0).validate().is_err());
        assert!(cfg().with_roi_radius(0).validate().is_err());
        assert!(cfg().with_min_variance(-1.0).validate().is_err());
        assert!(cfg().with_min_score(f32::NAN).validate().is_err());
        assert_eq!(
            cfg().with_parallel(true).validate().is_ok(),
            cfg!(feature = "rayon")
        );
    }
}
