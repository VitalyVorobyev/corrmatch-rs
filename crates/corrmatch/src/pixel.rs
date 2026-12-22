//! Pixel types and the arithmetic the matcher needs from them.
//!
//! Every score is formed from three window sums: `ΣI`, `ΣI²` and `ΣIT`. For
//! integer pixels they are exact, so the result does not depend on how the
//! work is split into SIMD lanes, rows or threads. For `f32` pixels the sums
//! are accumulated in `f64` in one fixed order.

use crate::image::ImageView;
use crate::kernel::{Metric, TemplateStats};
use crate::template::plan::TemplatePlan;
use std::fmt::Debug;

/// Pixel type supported by the matcher: `u8`, `u16` or `f32`.
///
/// This trait is sealed; it cannot be implemented outside this crate.
pub trait Pixel: sealed::Sample {}

impl Pixel for u8 {}
impl Pixel for u16 {}
impl Pixel for f32 {}

pub(crate) mod sealed {
    use super::*;

    /// Accumulator for window sums.
    pub trait Sum:
        Copy
        + Default
        + Debug
        + Send
        + Sync
        + std::ops::Add<Output = Self>
        + std::ops::Sub<Output = Self>
        + std::ops::AddAssign
    {
    }

    impl Sum for u64 {}
    impl Sum for f64 {}

    /// Crate-private half of [`Pixel`](super::Pixel).
    pub trait Sample: Copy + Default + PartialEq + Debug + Send + Sync + 'static {
        /// Accumulator wide enough for exact sums (integers) or `f64` sums.
        type Sum: Sum;

        /// Holds intermediate values of the pyramid filter.
        type Wide: Copy + Default + Send + Sync;

        /// Whether sums are exact, so that additions may be reordered freely.
        const EXACT: bool;

        /// Smallest grey-level standard deviation that still carries
        /// information after quantization to this type.
        const QUANTIZATION_STD: f64;

        fn to_f32(self) -> f32;

        /// Rounds and saturates to the pixel range.
        fn from_f32(value: f32) -> Self;

        /// `false` for NaN and infinities.
        fn is_finite(self) -> bool;

        /// Writes running sums of `row` and its squares to `sum[1..]` and
        /// `sumsq[1..]`; element 0 is set to zero.
        fn prefix_sums(row: &[Self], sum: &mut [Self::Sum], sumsq: &mut [Self::Sum]);

        /// Computes `ΣIT` for the placements `x0..x0 + out.len()` in row `y`.
        fn correlate_row(
            image: ImageView<'_, Self>,
            plan: &TemplatePlan<Self>,
            x0: usize,
            y: usize,
            out: &mut [Self::Sum],
        );

        /// Turns window sums into scores. Windows without a defined score get
        /// negative infinity.
        fn score_row(
            metric: Metric,
            stats: &TemplateStats,
            min_variance: f64,
            sums: WindowRow<'_, Self::Sum>,
            out: &mut [f32],
        );

        /// Applies `[1 3 3 1]` along a row and keeps every second sample.
        /// `padded` is the source row with one replicated pixel in
        /// front and at least one behind.
        fn halve_row(padded: &[Self], out: &mut [Self::Wide]);

        /// Combines four rows from [`halve_row`](Self::halve_row) with
        /// `[1 3 3 1]`, divides by 64 and rounds half up.
        fn combine_rows(rows: [&[Self::Wide]; 4], out: &mut [Self]);
    }

    /// Window sums for consecutive placements.
    #[derive(Clone, Copy)]
    pub struct WindowRow<'a, S> {
        pub sum: &'a [S],
        pub sumsq: &'a [S],
        pub dot: &'a [S],
    }
}
