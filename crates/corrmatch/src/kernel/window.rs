//! Prefix sums that make the per-window sums of `I` and `I²` cheap.

use crate::image::ImageView;
use crate::pixel::Pixel;
use crate::template::plan::TemplatePlan;

/// Prefix sums over a rectangular part of an image.
///
/// Two layouts share the storage. Rectangular templates use a summed-area
/// table, four lookups per window. Templates made of pixel runs use one running
/// sum per row, two lookups per run.
pub(crate) struct WindowSums<P: Pixel> {
    x0: usize,
    y0: usize,
    stride: usize,
    cumulative: bool,
    sum: Vec<P::Sum>,
    sumsq: Vec<P::Sum>,
}

impl<P: Pixel> WindowSums<P> {
    /// Builds sums for the `width` x `height` region at `(x0, y0)`.
    ///
    /// `cumulative` selects the summed-area layout.
    pub(crate) fn build(
        image: ImageView<'_, P>,
        (x0, y0): (usize, usize),
        (width, height): (usize, usize),
        cumulative: bool,
    ) -> Self {
        let stride = width + 1;
        // The first row stays zero; only the summed-area layout reads it.
        let len = (height + 1) * stride;
        let mut sum = vec![P::Sum::default(); len];
        let mut sumsq = vec![P::Sum::default(); len];
        for y in 0..height {
            let row = &image.row(y0 + y).expect("region inside the image")[x0..x0 + width];
            let start = (y + 1) * stride;
            P::prefix_sums(
                row,
                &mut sum[start..start + stride],
                &mut sumsq[start..start + stride],
            );
            if cumulative {
                for table in [&mut sum, &mut sumsq] {
                    let (above, current) = table[start - stride..].split_at_mut(stride);
                    for (v, &a) in current[..stride].iter_mut().zip(above.iter()) {
                        *v += a;
                    }
                }
            }
        }
        Self {
            x0,
            y0,
            stride,
            cumulative,
            sum,
            sumsq,
        }
    }

    /// Writes `ΣI` and `ΣI²` under `plan` for the placements `x..x + sum.len()`
    /// in row `y`.
    pub(crate) fn window_row(
        &self,
        plan: &TemplatePlan<P>,
        x: usize,
        y: usize,
        sum: &mut [P::Sum],
        sumsq: &mut [P::Sum],
    ) {
        let (x, y) = (x - self.x0, y - self.y0);
        let count = sum.len();
        if self.cumulative {
            debug_assert!(plan.is_rectangle());
            let top = y * self.stride + x;
            let bottom = (y + plan.height()) * self.stride + x;
            let right = plan.width();
            for (table, out) in [(&self.sum, sum), (&self.sumsq, sumsq)] {
                let a = &table[top..top + count];
                let b = &table[top + right..top + right + count];
                let c = &table[bottom..bottom + count];
                let d = &table[bottom + right..bottom + right + count];
                for ((((out, &a), &b), &c), &d) in out.iter_mut().zip(a).zip(b).zip(c).zip(d) {
                    *out = (d - c) - (b - a);
                }
            }
            return;
        }
        for (table, out) in [(&self.sum, sum), (&self.sumsq, sumsq)] {
            out.fill(P::Sum::default());
            for run in plan.runs() {
                let start = (y + run.y as usize + 1) * self.stride + x + run.x as usize;
                let end = start + run.len as usize;
                let left = &table[start..start + count];
                let right = &table[end..end + count];
                for ((out, &left), &right) in out.iter_mut().zip(left).zip(right) {
                    *out += right - left;
                }
            }
        }
    }
}
