//! Template pixels in the layout the kernels consume.

use crate::image::ImageView;
use crate::kernel::TemplateStats;
use crate::pixel::Pixel;
use crate::util::{CorrMatchError, CorrMatchResult};

/// Horizontal run of template pixels, relative to the plan's top-left corner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Run {
    /// Row.
    pub(crate) y: u32,
    /// First column.
    pub(crate) x: u32,
    /// Number of pixels.
    pub(crate) len: u32,
    /// Index of the first pixel in [`TemplatePlan::pixels`].
    pub(crate) start: u32,
}

/// A template at one pyramid level and pose: its pixels, packed run after run,
/// and the sums every score needs.
#[derive(Clone, Debug)]
pub struct TemplatePlan<P> {
    origin: (i32, i32),
    width: usize,
    height: usize,
    runs: Vec<Run>,
    pixels: Vec<P>,
    stats: TemplateStats,
}

impl<P: Pixel> TemplatePlan<P> {
    /// Builds a plan from pixels given in scan order.
    ///
    /// Coordinates may be negative; the plan's corner becomes the top-left
    /// corner of their bounding box and is reported by [`origin`](Self::origin).
    pub(crate) fn from_pixels(
        items: impl IntoIterator<Item = (i32, i32, P)>,
    ) -> CorrMatchResult<Self> {
        // Runs keep absolute coordinates until the bounding box is known.
        let mut spans: Vec<(i32, i32, u32)> = Vec::new();
        let mut pixels = Vec::new();
        for (x, y, value) in items {
            match spans.last_mut() {
                Some((sx, sy, len)) if *sy == y && *sx + *len as i32 == x => *len += 1,
                _ => spans.push((x, y, 1)),
            }
            pixels.push(value);
        }
        let empty = CorrMatchError::DegenerateTemplate {
            reason: "mask has no valid pixels",
        };
        if pixels.len() > u32::MAX as usize {
            return Err(CorrMatchError::DegenerateTemplate {
                reason: "template has too many pixels",
            });
        }
        let x_min = spans.iter().map(|s| s.0).min().ok_or(empty)?;
        let x_max = spans
            .iter()
            .map(|s| s.0 + s.2 as i32)
            .max()
            .unwrap_or(x_min);
        let y_min = spans[0].1;
        let y_max = spans[spans.len() - 1].1;

        let mut start = 0u32;
        let runs: Vec<Run> = spans
            .iter()
            .map(|&(x, y, len)| {
                let run = Run {
                    y: (y - y_min) as u32,
                    x: (x - x_min) as u32,
                    len,
                    start,
                };
                start += len;
                run
            })
            .collect();

        let (sum, sumsq) = pixels.iter().fold((0.0f64, 0.0f64), |(s, q), &v| {
            let v = f64::from(v.to_f32());
            (s + v, q + v * v)
        });
        let count = pixels.len() as f64;
        Ok(Self {
            origin: (x_min, y_min),
            width: (x_max - x_min) as usize,
            height: (y_max - y_min) as usize + 1,
            runs,
            pixels,
            stats: TemplateStats {
                count,
                sum,
                sumsq,
                scatter: count * sumsq - sum * sum,
            },
        })
    }

    /// Builds a plan from the pixels of `view` where `mask` is non-zero.
    pub(crate) fn from_mask(view: ImageView<'_, P>, mask: &[u8]) -> CorrMatchResult<Self> {
        let (width, height) = (view.width(), view.height());
        let (needed, got) = (width * height, mask.len());
        if got < needed {
            return Err(CorrMatchError::BufferTooSmall { needed, got });
        }
        if got > needed {
            return Err(CorrMatchError::BufferTooLarge { needed, got });
        }
        let rows = mask.chunks_exact(width).enumerate();
        Self::from_pixels(rows.flat_map(|(y, mask)| {
            let row = view.row(y).expect("row inside the view");
            row.iter()
                .zip(mask)
                .enumerate()
                .filter(|(_, (_, &m))| m != 0)
                .map(move |(x, (&v, _))| (x as i32, y as i32, v))
        }))
    }

    /// Offset from the coordinate origin of the input pixels to the corner.
    pub(crate) fn origin(&self) -> (i32, i32) {
        self.origin
    }

    pub(crate) fn width(&self) -> usize {
        self.width
    }

    pub(crate) fn height(&self) -> usize {
        self.height
    }

    pub(crate) fn pixels(&self) -> &[P] {
        &self.pixels
    }

    pub(crate) fn stats(&self) -> &TemplateStats {
        &self.stats
    }

    /// Whether every pixel of the bounding box belongs to the template.
    pub(crate) fn is_rectangle(&self) -> bool {
        self.pixels.len() == self.width * self.height
    }

    /// Approximate heap memory in bytes.
    pub(crate) fn memory(&self) -> usize {
        std::mem::size_of_val(&self.pixels[..]) + std::mem::size_of_val(&self.runs[..])
    }

    /// Standard deviation of the template pixels.
    pub(crate) fn std_dev(&self) -> f64 {
        self.stats.scatter.max(0.0).sqrt() / self.stats.count
    }
}

impl<P> TemplatePlan<P> {
    pub(crate) fn runs(&self) -> &[Run] {
        &self.runs
    }

    /// Whether runs are short on average and all below `longest` pixels.
    pub(crate) fn has_short_runs(&self, average: usize, longest: usize) -> bool {
        self.pixels.len() <= average * self.runs.len() && self.width <= longest
    }

    pub(crate) fn run_pixels(&self, run: &Run) -> &[P] {
        &self.pixels[run.start as usize..][..run.len as usize]
    }
}
