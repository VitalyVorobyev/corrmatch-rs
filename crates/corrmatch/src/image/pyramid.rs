//! Image pyramid.
//!
//! Each level is low-pass filtered with the separable kernel `[1 3 3 1] / 8` and
//! then decimated by two. The kernel has even length, so pixel `x` of a level
//! covers pixels `2x` and `2x + 1` of the level below, exactly like a 2x2 mean,
//! but it passes a quarter of the energy at the new Nyquist frequency. That
//! energy would alias: it changes with the sub-pixel position of an object and
//! lowers the coarse score at the true position.
//!
//! Integer pixels are filtered in exact integer arithmetic with a single
//! rounding per level. Borders are replicated.

use crate::image::{ImageView, OwnedImage};
use crate::pixel::Pixel;

/// Image levels, coarsest last. Level 0 is borrowed, not copied.
pub(crate) struct Pyramid<'a, P: Pixel> {
    base: ImageView<'a, P>,
    levels: Vec<OwnedImage<P>>,
}

impl<'a, P: Pixel> Pyramid<'a, P> {
    /// Builds at most `max_levels` levels, including the base.
    pub(crate) fn build(base: ImageView<'a, P>, max_levels: usize) -> Self {
        let mut levels: Vec<OwnedImage<P>> = Vec::new();
        while levels.len() + 1 < max_levels {
            let src = levels.last().map_or(base, OwnedImage::view);
            if src.width() < 2 || src.height() < 2 {
                break;
            }
            levels.push(halve(src));
        }
        Self { base, levels }
    }

    pub(crate) fn num_levels(&self) -> usize {
        self.levels.len() + 1
    }

    pub(crate) fn level(&self, index: usize) -> ImageView<'_, P> {
        match index {
            0 => self.base,
            _ => self.levels[index - 1].view(),
        }
    }
}

/// Filters and decimates by two. Both dimensions must be at least 2.
pub(crate) fn halve<P: Pixel>(src: ImageView<'_, P>) -> OwnedImage<P> {
    let (width, height) = (src.width() / 2, src.height() / 2);
    let mut out = vec![P::default(); width * height];

    // Horizontally filtered source rows `2y - 1 ..= 2y + 2`.
    let mut window: [Vec<P::Wide>; 4] = std::array::from_fn(|_| vec![P::Wide::default(); width]);
    let mut padded = vec![P::default(); 2 * width + 2];
    let mut filter = |y: usize, out: &mut [P::Wide]| {
        let row = src.row(y.min(src.height() - 1)).expect("row in bounds");
        padded[0] = row[0];
        padded[1..=2 * width].copy_from_slice(&row[..2 * width]);
        padded[2 * width + 1] = row[(2 * width).min(row.len() - 1)];
        P::halve_row(&padded, out);
    };
    filter(0, &mut window[2]);
    filter(0, &mut window[3]);
    // `window[3]` holds row 2y + 2 of the previous step, i.e. row 2y here.
    for (y, out) in out.chunks_exact_mut(width).enumerate() {
        window.rotate_left(2);
        filter(2 * y + 1, &mut window[2]);
        filter(2 * y + 2, &mut window[3]);
        let [a, b, c, d] = &window;
        P::combine_rows([a, b, c, d], out);
    }
    OwnedImage::new(out, width, height).expect("dimensions match the buffer")
}
