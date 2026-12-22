//! Standalone masked rotation.

use crate::image::{ImageView, OwnedImage};
use crate::pixel::Pixel;

/// Rotates an image about its centre, keeping its size, and returns a validity
/// mask.
///
/// The centre is `((w - 1) / 2, (h - 1) / 2)` and positive angles turn +x
/// towards +y (clockwise on screen). Pixels whose source position lies inside
/// the image are bilinearly interpolated and get mask 1; all others are set to
/// `fill` with mask 0.
///
/// The matcher itself does not clip rotated templates to the original size; use
/// this function to visualize or synthesize rotated patches.
pub fn rotate_bilinear_masked<P: Pixel>(
    src: ImageView<'_, P>,
    angle_deg: f32,
    fill: P,
) -> (OwnedImage<P>, Vec<u8>) {
    let (width, height) = (src.width(), src.height());
    let mut out = vec![fill; width * height];
    let mut mask = vec![0u8; width * height];
    let (sin, cos) = f64::from(angle_deg).to_radians().sin_cos();
    let (max_x, max_y) = ((width - 1) as f64, (height - 1) as f64);
    let (cx, cy) = (max_x * 0.5, max_y * 0.5);
    // Accept edge pixels that rounding pushes marginally outside.
    let tolerance = 1e-6;
    let locate = |v: f64, max: f64| {
        if v < -tolerance || v > max + tolerance || v.is_nan() {
            return None;
        }
        let v = v.clamp(0.0, max);
        let low = v as usize;
        Some((low, (low + 1).min(max as usize), (v - low as f64) as f32))
    };
    for (y, (out, mask)) in out
        .chunks_exact_mut(width)
        .zip(mask.chunks_exact_mut(width))
        .enumerate()
    {
        let dy = y as f64 - cy;
        for (x, (out, mask)) in out.iter_mut().zip(mask).enumerate() {
            let dx = x as f64 - cx;
            let source = (
                locate(cx + cos * dx + sin * dy, max_x),
                locate(cy - sin * dx + cos * dy, max_y),
            );
            let (Some((x0, x1, fx)), Some((y0, y1, fy))) = source else {
                continue;
            };
            let row0 = src.row(y0).expect("row in bounds");
            let row1 = src.row(y1).expect("row in bounds");
            let lerp = |row: &[P]| row[x0].to_f32() * (1.0 - fx) + row[x1].to_f32() * fx;
            *out = P::from_f32(lerp(row0) * (1.0 - fy) + lerp(row1) * fy);
            *mask = 1;
        }
    }
    let image = OwnedImage::new(out, width, height).expect("same size as the source");
    (image, mask)
}
