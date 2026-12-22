//! Summed-area tables for fast window statistics.

use crate::image::ImageView;
use crate::util::math::centered_sumsq;
use crate::util::{CorrMatchError, CorrMatchResult};

/// Precomputed summed-area tables for intensity and squared intensity.
///
/// The tables are exact integers. `f32` tables lose whole units once the running
/// sum passes 2^24, which on images around a megapixel makes the variance of a
/// window meaningless.
#[derive(Clone, Debug)]
pub(crate) struct IntegralImages {
    width: usize,
    height: usize,
    stride: usize,
    sum: Vec<u64>,
    sumsq: Vec<u64>,
}

impl IntegralImages {
    /// Builds integral images for a grayscale view.
    pub(crate) fn from_u8(view: ImageView<'_, u8>) -> CorrMatchResult<Self> {
        let width = view.width();
        let height = view.height();
        let stride = width
            .checked_add(1)
            .ok_or(CorrMatchError::InvalidDimensions { width, height })?;
        let len = (height + 1)
            .checked_mul(stride)
            .ok_or(CorrMatchError::InvalidDimensions { width, height })?;
        let mut sum = vec![0u64; len];
        let mut sumsq = vec![0u64; len];

        for y in 0..height {
            let row = view.row(y).ok_or_else(|| {
                let needed = (y + 1)
                    .checked_mul(view.stride())
                    .and_then(|v| v.checked_add(view.width()))
                    .unwrap_or(usize::MAX);
                CorrMatchError::BufferTooSmall {
                    needed,
                    got: view.as_slice().len(),
                }
            })?;
            let base = (y + 1) * stride;
            let prev = y * stride;
            let mut row_sum = 0u64;
            let mut row_sumsq = 0u64;
            for x in 0..width {
                let v = u64::from(row[x]);
                row_sum += v;
                row_sumsq += v * v;
                let idx = base + x + 1;
                sum[idx] = sum[prev + x + 1] + row_sum;
                sumsq[idx] = sumsq[prev + x + 1] + row_sumsq;
            }
        }

        Ok(Self {
            width,
            height,
            stride,
            sum,
            sumsq,
        })
    }

    /// Returns the sum of pixel intensities over a rectangle.
    #[inline]
    pub(crate) fn sum_rect(&self, x: usize, y: usize, width: usize, height: usize) -> u64 {
        Self::rect(&self.sum, self.stride, x, y, width, height)
    }

    /// Returns the sum of squared intensities over a rectangle.
    #[inline]
    pub(crate) fn sumsq_rect(&self, x: usize, y: usize, width: usize, height: usize) -> u64 {
        Self::rect(&self.sumsq, self.stride, x, y, width, height)
    }

    /// Returns `sum((I - mean)^2)` over a rectangle. The subtraction is done in
    /// `f64` from exact sums, so it does not cancel away for large or
    /// low-contrast windows.
    #[inline]
    pub(crate) fn centered_sumsq_rect(
        &self,
        x: usize,
        y: usize,
        width: usize,
        height: usize,
    ) -> f32 {
        centered_sumsq(
            self.sum_rect(x, y, width, height),
            self.sumsq_rect(x, y, width, height),
            (width * height) as f64,
        )
    }

    #[inline]
    fn rect(table: &[u64], stride: usize, x: usize, y: usize, width: usize, height: usize) -> u64 {
        let x1 = x + width;
        let y1 = y + height;
        let a = table[y * stride + x];
        let b = table[y * stride + x1];
        let c = table[y1 * stride + x];
        let d = table[y1 * stride + x1];
        (d + a) - (b + c)
    }

    /// Returns the image width the integrals were built from.
    pub(crate) fn width(&self) -> usize {
        self.width
    }

    /// Returns the image height the integrals were built from.
    pub(crate) fn height(&self) -> usize {
        self.height
    }
}
