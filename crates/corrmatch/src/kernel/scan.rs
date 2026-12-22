//! Dense scan of placements for one template pose.

use crate::image::ImageView;
use crate::kernel::window::WindowSums;
use crate::kernel::Metric;
use crate::pixel::sealed::WindowRow;
use crate::pixel::Pixel;
use crate::template::plan::TemplatePlan;

/// Inclusive range of placements, given as the top-left corner of the plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Placements {
    pub(crate) x0: usize,
    pub(crate) y0: usize,
    pub(crate) x1: usize,
    pub(crate) y1: usize,
}

/// Scoring parameters shared by a whole search.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ScoreParams {
    pub(crate) metric: Metric,
    pub(crate) min_variance: f64,
}

/// Everything needed to score one pose on one image level.
pub(crate) struct Scorer<'a, P: Pixel> {
    pub(crate) image: ImageView<'a, P>,
    pub(crate) sums: &'a WindowSums<P>,
    pub(crate) plan: &'a TemplatePlan<P>,
    pub(crate) params: ScoreParams,
}

/// Reusable row buffers, so that scanning allocates once per scan.
pub(crate) struct RowBuffers<S> {
    sum: Vec<S>,
    sumsq: Vec<S>,
    dot: Vec<S>,
}

impl<P: Pixel> Scorer<'_, P> {
    pub(crate) fn buffers(&self, count: usize) -> RowBuffers<P::Sum> {
        RowBuffers {
            sum: vec![P::Sum::default(); count],
            sumsq: vec![P::Sum::default(); count],
            dot: vec![P::Sum::default(); count],
        }
    }

    /// Scores the placements `x0..x0 + out.len()` in row `y`.
    pub(crate) fn score_row(
        &self,
        x0: usize,
        y: usize,
        buffers: &mut RowBuffers<P::Sum>,
        out: &mut [f32],
    ) {
        let count = out.len();
        let (sum, sumsq, dot) = (
            &mut buffers.sum[..count],
            &mut buffers.sumsq[..count],
            &mut buffers.dot[..count],
        );
        self.sums.window_row(self.plan, x0, y, sum, sumsq);
        P::correlate_row(self.image, self.plan, x0, y, dot);
        P::score_row(
            self.params.metric,
            self.plan.stats(),
            self.params.min_variance,
            WindowRow { sum, sumsq, dot },
            out,
        );
    }

    /// Reports every local maximum of the score in rows `y0..=y1` of `area`.
    ///
    /// A placement is a maximum if no 8-neighbour inside `area` scores higher;
    /// on a plateau the first one in scan order wins. Rows of `area` just
    /// outside `y0..=y1` are scored for comparison but not reported, so an area
    /// split into row blocks yields the same maxima as a single scan.
    pub(crate) fn local_maxima(
        &self,
        area: Placements,
        (y0, y1): (usize, usize),
        mut report: impl FnMut(usize, usize, f32),
    ) {
        let count = area.x1 - area.x0 + 1;
        let mut buffers = self.buffers(count);
        // Scores of three consecutive rows, padded by one column on each side.
        let blank = vec![f32::NEG_INFINITY; count + 2];
        let mut above = blank.clone();
        let mut row = blank.clone();
        let mut below = blank.clone();
        if y0 > area.y0 {
            self.score_row(area.x0, y0 - 1, &mut buffers, &mut above[1..=count]);
        }
        self.score_row(area.x0, y0, &mut buffers, &mut row[1..=count]);
        for y in y0..=y1 {
            if y < area.y1 {
                self.score_row(area.x0, y + 1, &mut buffers, &mut below[1..=count]);
            } else {
                below.copy_from_slice(&blank);
            }
            for x in 1..=count {
                let score = row[x];
                if score == f32::NEG_INFINITY || row[x - 1] >= score || row[x + 1] > score {
                    continue;
                }
                let earlier = above[x - 1].max(above[x]).max(above[x + 1]);
                let later = below[x - 1].max(below[x]).max(below[x + 1]);
                if earlier < score && later <= score {
                    report(area.x0 + x - 1, y, score);
                }
            }
            std::mem::swap(&mut above, &mut row);
            std::mem::swap(&mut row, &mut below);
        }
    }
}
