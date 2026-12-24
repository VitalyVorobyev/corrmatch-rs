//! Building blocks for custom pipelines: rotate a patch, score a masked
//! template at chosen positions, or scan one resolution exhaustively.
//!
//! Most users want [`Matcher`](crate::Matcher) instead.
//!
//! ```
//! use corrmatch::lowlevel::MaskedTemplate;
//! use corrmatch::{ImageView, Metric};
//!
//! # fn main() -> corrmatch::CorrMatchResult<()> {
//! let image: Vec<u8> = (0..32 * 32).map(|i| (i * i / 7 % 251) as u8).collect();
//! let image = ImageView::from_slice(&image, 32, 32)?;
//!
//! // Use an 8x8 patch as the template and ignore its first column.
//! let patch = image.roi(5, 9, 8, 8)?;
//! let mask: Vec<u8> = (0..64).map(|i| u8::from(i % 8 != 0)).collect();
//! let template = MaskedTemplate::new(patch, &mask)?;
//!
//! let peaks = template.scan(image, Metric::Zncc, 3, 0.0);
//! assert_eq!((peaks[0].x, peaks[0].y), (5, 9));
//! assert_eq!(template.score_at(image, Metric::Zncc, 5, 9, 0.0), Some(1.0));
//! # Ok(())
//! # }
//! ```

pub use crate::template::rotate::rotate_bilinear_masked;

use crate::bank::PoseIndex;
use crate::image::ImageView;
use crate::kernel::scan::{Placements, ScoreParams, Scorer};
use crate::kernel::window::WindowSums;
use crate::kernel::Metric;
use crate::pixel::Pixel;
use crate::search::candidates::{Candidate, TopK};
use crate::template::plan::TemplatePlan;
use crate::util::CorrMatchResult;

/// A template restricted to the pixels selected by a mask.
#[derive(Clone, Debug)]
pub struct MaskedTemplate<P = u8> {
    plan: TemplatePlan<P>,
    width: usize,
    height: usize,
}

/// A local maximum of the score. Positions are the top-left corner of the
/// template, in whole pixels.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Peak {
    /// Column.
    pub x: usize,
    /// Row.
    pub y: usize,
    /// Score, higher is better.
    pub score: f32,
}

impl<P: Pixel> MaskedTemplate<P> {
    /// Selects the pixels of `template` where `mask` is non-zero.
    ///
    /// `mask` holds one byte per template pixel in row-major order. Returns an
    /// error if it has the wrong length or selects nothing.
    pub fn new(template: ImageView<'_, P>, mask: &[u8]) -> CorrMatchResult<Self> {
        Ok(Self {
            plan: TemplatePlan::from_mask(template, mask)?,
            width: template.width(),
            height: template.height(),
        })
    }

    /// Returns the number of selected pixels.
    pub fn num_pixels(&self) -> usize {
        self.plan.pixels().len()
    }

    /// Scores the template with its top-left corner at `(x, y)`.
    ///
    /// Returns `None` if the template does not fit there, or if the metric is
    /// ZNCC and the variance of the image under the template is not above
    /// `min_variance`.
    pub fn score_at(
        &self,
        image: ImageView<'_, P>,
        metric: Metric,
        x: usize,
        y: usize,
        min_variance: f32,
    ) -> Option<f32> {
        let area = self.placements(&image)?;
        if x > area.x1 || y > area.y1 {
            return None;
        }
        // The plan covers the bounding box of the mask only.
        let (x, y) = (x + self.origin().0, y + self.origin().1);
        let size = (self.plan.width(), self.plan.height());
        let sums = WindowSums::build(image, (x, y), size, self.plan.is_rectangle());
        let scorer = self.scorer(image, &sums, metric, min_variance);
        let mut score = [f32::NEG_INFINITY];
        scorer.score_row(x, y, &mut scorer.buffers(1), &mut score);
        (score[0] > f32::NEG_INFINITY).then_some(score[0])
    }

    /// Scores every placement and returns the `k` best local maxima, best first.
    pub fn scan(
        &self,
        image: ImageView<'_, P>,
        metric: Metric,
        k: usize,
        min_variance: f32,
    ) -> Vec<Peak> {
        let Some(area) = self.placements(&image) else {
            return Vec::new();
        };
        let origin = self.origin();
        let area = Placements {
            x0: origin.0,
            y0: origin.1,
            x1: area.x1 + origin.0,
            y1: area.y1 + origin.1,
        };
        let size = (image.width(), image.height());
        let sums = WindowSums::build(image, (0, 0), size, self.plan.is_rectangle());
        let mut best = TopK::new(k);
        self.scorer(image, &sums, metric, min_variance)
            .local_maxima(area, (area.y0, area.y1), |x, y, score| {
                best.push(Candidate {
                    x: x as i32,
                    y: y as i32,
                    pose: PoseIndex { scale: 0, angle: 0 },
                    score,
                });
            });
        best.into_vec()
            .into_iter()
            .map(|c| Peak {
                x: c.x as usize - origin.0,
                y: c.y as usize - origin.1,
                score: c.score,
            })
            .collect()
    }

    fn origin(&self) -> (usize, usize) {
        let (x, y) = self.plan.origin();
        (x as usize, y as usize)
    }

    fn placements(&self, image: &ImageView<'_, P>) -> Option<Placements> {
        Some(Placements {
            x0: 0,
            y0: 0,
            x1: image.width().checked_sub(self.width)?,
            y1: image.height().checked_sub(self.height)?,
        })
    }

    fn scorer<'a>(
        &'a self,
        image: ImageView<'a, P>,
        sums: &'a WindowSums<P>,
        metric: Metric,
        min_variance: f32,
    ) -> Scorer<'a, P> {
        Scorer {
            image,
            sums,
            plan: &self.plan,
            params: ScoreParams {
                metric,
                min_variance: f64::from(min_variance),
            },
        }
    }
}
