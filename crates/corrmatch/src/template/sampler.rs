//! Renders the template at any pyramid level, rotation and scale.
//!
//! An object seen at pyramid level `l` has been low-pass filtered `l` times. To
//! produce the matching template, the full-resolution template is filtered the
//! same way without decimation, then sampled on the rotated and scaled grid of
//! the level. This costs one interpolation per *coarse* pixel instead of
//! rotating the whole template for every pose.
//!
//! Coordinates are relative to an integer *anchor* near the template centre.
//! The centre sits at `anchor + offset`, where the offset depends on the level
//! but not on the pose, so placements of different poses are comparable.

use crate::image::ImageView;
use crate::pixel::Pixel;
use crate::template::plan::TemplatePlan;
use crate::util::CorrMatchResult;
use std::sync::OnceLock;

/// Rotation (degrees, positive turns +x towards +y) and scale of a template.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Pose {
    pub(crate) angle_deg: f64,
    pub(crate) scale: f64,
}

impl Pose {
    pub(crate) const IDENTITY: Self = Self {
        angle_deg: 0.0,
        scale: 1.0,
    };
}

/// Template size and centre at one pyramid level.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LevelGeometry {
    /// Template size at this level.
    pub(crate) size: (usize, usize),
    /// Anchor pixel of the unrotated template.
    pub(crate) anchor: (i32, i32),
    /// Template centre minus anchor, in `[0, 1)`.
    pub(crate) offset: (f64, f64),
}

impl LevelGeometry {
    pub(crate) fn new(width: usize, height: usize, level: usize) -> Self {
        let axis = |size: usize| {
            // Pixel centres are at integers, so the edge of pixel 0 is at -0.5.
            let centre = size as f64 / (1u64 << (level + 1)) as f64 - 0.5;
            let anchor = centre.max(0.0).floor();
            (anchor as i32, centre - anchor)
        };
        let ((ax, ox), (ay, oy)) = (axis(width), axis(height));
        Self {
            size: (width >> level, height >> level),
            anchor: (ax, ay),
            offset: (ox, oy),
        }
    }
}

/// Template filtered for every pyramid level at full resolution.
pub(crate) struct TemplateSampler {
    width: usize,
    height: usize,
    /// Replicated border around the template.
    pad: usize,
    /// `filtered[l][p]` equals level `l` of the image pyramid at the pixel whose
    /// centre is `p + (2^l - 1) / 2`.
    filtered: Vec<Vec<f32>>,
    /// Coefficients of the cubic B-spline through `filtered[0]` minus its mean,
    /// computed on first use.
    spline: OnceLock<Vec<f32>>,
}

impl TemplateSampler {
    /// Prepares sampling for levels `0..=max_level`.
    pub(crate) fn new<P: Pixel>(view: ImageView<'_, P>, max_level: usize) -> Self {
        let (width, height) = (view.width(), view.height());
        let pad = 3 << max_level;
        let mut base = Vec::with_capacity((width + 2 * pad) * (height + 2 * pad));
        for y in 0..height + 2 * pad {
            let row = view
                .row(y.saturating_sub(pad).min(height - 1))
                .expect("row inside the template");
            base.extend(
                (0..width + 2 * pad).map(|x| row[x.saturating_sub(pad).min(width - 1)].to_f32()),
            );
        }
        let mut sampler = Self {
            spline: OnceLock::new(),
            width,
            height,
            pad,
            filtered: vec![base],
        };
        for level in 0..max_level {
            let next = sampler.filter(&sampler.filtered[level], 1 << level);
            sampler.filtered.push(next);
        }
        sampler
    }

    fn stride(&self) -> usize {
        self.width + 2 * self.pad
    }

    /// Undecimated `[1 3 3 1] / 8` with taps `spacing` pixels apart, the first
    /// one at `-spacing`.
    fn filter(&self, src: &[f32], spacing: usize) -> Vec<f32> {
        let stride = self.stride();
        let rows = self.height + 2 * self.pad;
        let weighted = |a: f32, b: f32, c: f32, d: f32| (a + 3.0 * (b + c) + d) * 0.125;
        let taps = |i: usize, len: usize| {
            [
                i.saturating_sub(spacing),
                i,
                (i + spacing).min(len - 1),
                (i + 2 * spacing).min(len - 1),
            ]
        };
        let mut horizontal = Vec::with_capacity(src.len());
        for row in src.chunks_exact(stride) {
            horizontal.extend((0..stride).map(|x| {
                let [a, b, c, d] = taps(x, stride);
                weighted(row[a], row[b], row[c], row[d])
            }));
        }
        let mut out = Vec::with_capacity(src.len());
        for y in 0..rows {
            let [a, b, c, d] = taps(y, rows).map(|i| &horizontal[i * stride..(i + 1) * stride]);
            out.extend((0..stride).map(|x| weighted(a[x], b[x], c[x], d[x])));
        }
        out
    }

    /// Bilinear sample of filtered level `level` at template position `(x, y)`.
    #[inline]
    fn sample(&self, level: usize, x: f64, y: f64) -> f32 {
        let shift = self.pad as f64 - ((1u64 << level) - 1) as f64 * 0.5;
        let axis = |v: f64, size: usize| {
            let v = (v + shift).clamp(0.0, (size + 2 * self.pad - 1) as f64);
            let i = (v as usize).min(size + 2 * self.pad - 2);
            (i, (v - i as f64) as f32)
        };
        let ((i, fx), (j, fy)) = (axis(x, self.width), axis(y, self.height));
        let stride = self.stride();
        let data = &self.filtered[level][j * stride + i..];
        let top = data[0] + fx * (data[1] - data[0]);
        let bottom = data[stride] + fx * (data[stride + 1] - data[stride]);
        top + fy * (bottom - top)
    }

    /// Template width and height.
    pub(crate) fn size(&self) -> (usize, usize) {
        (self.width, self.height)
    }

    /// Value and gradient of a smooth surface through the full-resolution
    /// template, at a position inside the template. A constant is subtracted
    /// from the value.
    #[inline]
    pub(crate) fn smooth(&self, x: f64, y: f64) -> (f32, f32, f32) {
        /// Cubic B-spline weights of four neighbours, and their derivatives.
        fn weights(t: f32) -> ([f32; 4], [f32; 4]) {
            let s = 1.0 - t;
            let (first, last) = (s * s * s / 6.0, t * t * t / 6.0);
            let second = 2.0 / 3.0 - t * t + 3.0 * last;
            let (dfirst, dlast) = (-0.5 * s * s, 0.5 * t * t);
            let dsecond = 1.5 * t * t - 2.0 * t;
            (
                [first, second, 1.0 - first - second - last, last],
                [dfirst, dsecond, -dfirst - dsecond - dlast, dlast],
            )
        }
        let dot =
            |a: [f32; 4], b: [f32; 4]| (a[0] * b[0] + a[1] * b[1]) + (a[2] * b[2] + a[3] * b[3]);
        let (x, y) = (x + self.pad as f64, y + self.pad as f64);
        let (i, j) = (x as usize, y as usize);
        let (wx, dx) = weights((x - i as f64) as f32);
        let (wy, dy) = weights((y - j as f64) as f32);
        let spline = self
            .spline
            .get_or_init(|| spline_coefficients(&self.filtered[0], self.stride()));
        let rows = spline[(j - 1) * self.stride() + i - 1..].chunks(self.stride());
        let (mut value, mut slope) = ([0.0; 4], [0.0; 4]);
        for ((row, w), d) in rows.zip(wy).zip(dy) {
            for ((value, slope), &c) in value.iter_mut().zip(&mut slope).zip(row) {
                *value += w * c;
                *slope += d * c;
            }
        }
        (dot(value, wx), dot(value, dx), dot(slope, wx))
    }

    /// Scores the template against itself in another pose at full resolution,
    /// over the pixels both cover. Returns ZNCC and the negative mean squared
    /// difference, or `None` if there is no overlap or no contrast.
    pub(crate) fn self_score(&self, pose: Pose) -> Option<(f64, f64)> {
        let (sin, cos) = pose.angle_deg.to_radians().sin_cos();
        let (max_x, max_y) = ((self.width - 1) as f64, (self.height - 1) as f64);
        let (cx, cy) = (max_x * 0.5, max_y * 0.5);
        let (mut n, mut a, mut b) = (0.0, 0.0, 0.0);
        let (mut aa, mut bb, mut ab) = (0.0, 0.0, 0.0);
        for y in 0..self.height {
            let row = &self.filtered[0][(y + self.pad) * self.stride() + self.pad..];
            let dy = (y as f64 - cy) / pose.scale;
            for (x, &value) in row[..self.width].iter().enumerate() {
                let dx = (x as f64 - cx) / pose.scale;
                let (u, v) = (cx + cos * dx + sin * dy, cy - sin * dx + cos * dy);
                if !(0.0..=max_x).contains(&u) || !(0.0..=max_y).contains(&v) {
                    continue;
                }
                let (p, q) = (f64::from(value), f64::from(self.sample(0, u, v)));
                n += 1.0;
                a += p;
                b += q;
                aa += p * p;
                bb += q * q;
                ab += p * q;
            }
        }
        let scatter = (n * aa - a * a) * (n * bb - b * b);
        (scatter > 0.0).then(|| {
            let zncc = (n * ab - a * b) / scatter.sqrt();
            (zncc.min(1.0), -(aa - 2.0 * ab + bb).max(0.0) / n)
        })
    }

    /// Renders the template at `level` in the given pose.
    ///
    /// A pixel belongs to the result if its footprint, `2^level / scale`
    /// template pixels wide, lies inside the template.
    pub(crate) fn plan<P: Pixel>(
        &self,
        level: usize,
        pose: Pose,
    ) -> CorrMatchResult<TemplatePlan<P>> {
        let geometry = LevelGeometry::new(self.width, self.height, level);
        // Template pixels per level pixel.
        let ratio = f64::from(1u32 << level) / pose.scale;
        let (sin, cos) = pose.angle_deg.to_radians().sin_cos();
        let (width, height) = (self.width as f64, self.height as f64);
        let (cx, cy) = ((width - 1.0) * 0.5, (height - 1.0) * 0.5);

        // Blend the two filter levels that bracket the decimation ratio.
        let mip = ratio.log2().clamp(0.0, (self.filtered.len() - 1) as f64);
        let lower = mip.floor() as usize;
        let blend = (mip - lower as f64) as f32;

        // The tolerance keeps edge pixels that rounding pushes outside.
        let margin = 0.5 * ratio - 0.5 - 1e-3 * ratio;
        let inside = |v: f64, size: f64| v >= margin && v <= size - 1.0 - margin;

        let half_x = 0.5 * (cos.abs() * width + sin.abs() * height) / ratio;
        let half_y = 0.5 * (sin.abs() * width + cos.abs() * height) / ratio;
        let (reach_x, reach_y) = (half_x.ceil() as i32 + 1, half_y.ceil() as i32 + 1);

        let pixels = (-reach_y..=reach_y).flat_map(|dy| {
            let ry = (f64::from(dy) - geometry.offset.1) * ratio;
            (-reach_x..=reach_x).filter_map(move |dx| {
                let rx = (f64::from(dx) - geometry.offset.0) * ratio;
                let x = cx + cos * rx + sin * ry;
                let y = cy - sin * rx + cos * ry;
                if !inside(x, width) || !inside(y, height) {
                    return None;
                }
                let mut value = self.sample(lower, x, y);
                if blend > 0.0 {
                    value += blend * (self.sample(lower + 1, x, y) - value);
                }
                Some((dx, dy, P::from_f32(value)))
            })
        });
        TemplatePlan::from_pixels(pixels)
    }
}

/// Coefficients of the cubic B-spline that passes through all pixels.
///
/// The mean is subtracted first, which keeps small differences between large
/// `f32` values.
fn spline_coefficients(pixels: &[f32], stride: usize) -> Vec<f32> {
    let mean = pixels.iter().map(|&v| f64::from(v)).sum::<f64>() / pixels.len() as f64;
    let mut data: Vec<f64> = pixels.iter().map(|&v| f64::from(v) - mean).collect();
    let rows = data.len() / stride;
    filter_columns(&mut data, stride);
    data = transposed(&data, stride);
    filter_columns(&mut data, rows);
    data = transposed(&data, rows);
    data.into_iter().map(|v| v as f32).collect()
}

/// Inverts `[1 4 1] / 6` along the columns, as if the first and last row were
/// repeated forever.
fn filter_columns(data: &mut [f64], stride: usize) {
    // The inverse is a recursive filter, run down and then up.
    let pole = 3f64.sqrt() - 2.0;
    let settled = 1.0 / (1.0 - pole);
    let end: Vec<f64> = data[data.len() - stride..].to_vec();
    data[..stride].iter_mut().for_each(|v| *v *= settled);
    for y in 1..data.len() / stride {
        let (above, below) = data.split_at_mut(y * stride);
        for (v, last) in below[..stride].iter_mut().zip(&above[(y - 1) * stride..]) {
            *v += pole * last;
        }
    }
    let last = data.len() - stride;
    for (v, end) in data[last..].iter_mut().zip(end) {
        let limit = end * settled;
        *v = -pole * (limit * settled + (*v - limit) / (1.0 - pole * pole));
    }
    for y in (0..data.len() / stride - 1).rev() {
        let (above, below) = data.split_at_mut((y + 1) * stride);
        for (v, next) in above[y * stride..].iter_mut().zip(&below[..stride]) {
            *v = pole * (next - *v);
        }
    }
    data.iter_mut().for_each(|v| *v *= 6.0);
}

fn transposed(data: &[f64], stride: usize) -> Vec<f64> {
    (0..stride)
        .flat_map(|x| data.iter().skip(x).step_by(stride).copied())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::pyramid::Pyramid;

    fn texture(width: usize, height: usize) -> Vec<u8> {
        (0..width * height)
            .map(|i| {
                let (x, y) = ((i % width) as f32, (i / width) as f32);
                (128.0 + 60.0 * (x * 0.31 + y * 0.17).sin() + 50.0 * (y * 0.23 - x * 0.05).cos())
                    as u8
            })
            .collect()
    }

    /// The offset vectors from the template centre to each rendered pixel.
    fn offsets(
        sampler: &TemplateSampler,
        plan: &TemplatePlan<u8>,
        level: usize,
    ) -> Vec<(f64, f64)> {
        let offset = LevelGeometry::new(sampler.width, sampler.height, level).offset;
        plan.runs()
            .iter()
            .flat_map(|run| (0..run.len).map(move |i| (run.x + i, run.y)))
            .map(|(x, y)| {
                (
                    f64::from(x as i32 + plan.origin().0) - offset.0,
                    f64::from(y as i32 + plan.origin().1) - offset.1,
                )
            })
            .collect()
    }

    #[test]
    fn identity_reproduces_the_template() {
        for (width, height) in [(20, 15), (13, 8), (1, 4), (7, 1)] {
            let data = texture(width, height);
            let view = ImageView::from_slice(&data, width, height).unwrap();
            let plan = TemplateSampler::new(view, 0)
                .plan::<u8>(0, Pose::IDENTITY)
                .unwrap();
            assert_eq!((plan.width(), plan.height()), (width, height));
            assert_eq!(plan.pixels(), data);
            let anchor = LevelGeometry::new(width, height, 0).anchor;
            assert_eq!(plan.origin(), (-anchor.0, -anchor.1));
        }
    }

    #[test]
    fn the_smooth_surface_passes_through_the_pixels() {
        let (width, height) = (23, 9);
        let data = texture(width, height);
        let view = ImageView::from_slice(&data, width, height).unwrap();
        let sampler = TemplateSampler::new(view, 0);
        let constant = f32::from(data[0]) - sampler.smooth(0.0, 0.0).0;
        for (i, &pixel) in data.iter().enumerate() {
            let (x, y) = ((i % width) as f64, (i / width) as f64);
            let value = sampler.smooth(x, y).0 + constant;
            assert!((value - f32::from(pixel)).abs() < 1e-2);
        }
        // The derivatives are those of the value.
        let step = 1.0 / 64.0;
        for (x, y) in [(3.3, 4.8), (10.0, 5.5), (20.9, 2.1)] {
            let (_, du, dv) = sampler.smooth(x, y);
            let slope = |dx: f64, dy: f64| {
                let difference =
                    sampler.smooth(x + dx, y + dy).0 - sampler.smooth(x - dx, y - dy).0;
                difference / (2.0 * step) as f32
            };
            assert!((slope(step, 0.0) - du).abs() < 0.05, "{x}, {y}");
            assert!((slope(0.0, step) - dv).abs() < 0.05, "{x}, {y}");
        }
    }

    #[test]
    fn upright_levels_match_the_image_pyramid() {
        let data = texture(96, 72);
        let view = ImageView::from_slice(&data, 96, 72).unwrap();
        let sampler = TemplateSampler::new(view, 3);
        let pyramid = Pyramid::build(view, 4);
        for level in 0..4 {
            let plan = sampler.plan::<u8>(level, Pose::IDENTITY).unwrap();
            let expected = pyramid.level(level);
            assert_eq!(
                (plan.width(), plan.height()),
                (expected.width(), expected.height())
            );
            for (run, row) in plan.runs().iter().zip(expected.rows()) {
                // The image pyramid replicates borders at every level, the
                // sampler only once, so compare the interior.
                let edge = run.y == 0 || run.y as usize == expected.height() - 1;
                for (x, (&a, &b)) in plan.run_pixels(run).iter().zip(row).enumerate() {
                    let limit = if edge || x == 0 || x + 1 == row.len() {
                        8
                    } else {
                        1
                    };
                    assert!(a.abs_diff(b) <= limit, "level {level}: {a} vs {b}");
                }
            }
        }
    }

    #[test]
    fn a_quarter_turn_keeps_every_pixel() {
        let data = texture(31, 8);
        let view = ImageView::from_slice(&data, 31, 8).unwrap();
        let sampler = TemplateSampler::new(view, 0);
        for (angle_deg, scale) in [(90.0, 1.0), (180.0, 1.0), (-90.0, 1.0)] {
            let plan = sampler.plan::<u8>(0, Pose { angle_deg, scale }).unwrap();
            let mut sorted = plan.pixels().to_vec();
            let mut expected = data.clone();
            sorted.sort_unstable();
            expected.sort_unstable();
            if angle_deg == 180.0 {
                assert_eq!(sorted, expected);
            } else {
                // Width and height differ in parity: the grid shifts by half a
                // pixel along each axis, which costs one row and one column.
                assert_eq!((plan.width(), plan.height()), (7, 30));
            }
        }
        let square = ImageView::from_slice(&data[..64], 8, 8).unwrap();
        let sampler = TemplateSampler::new(square, 0);
        let pose = Pose {
            angle_deg: 90.0,
            scale: 1.0,
        };
        let plan = sampler.plan::<u8>(0, pose).unwrap();
        // +x turns towards +y: the first row becomes the last column.
        let last_column: Vec<u8> = plan
            .runs()
            .iter()
            .map(|run| plan.run_pixels(run)[7])
            .collect();
        assert_eq!(last_column, data[..8]);
    }

    #[test]
    fn every_pose_is_centred() {
        let data = texture(60, 25);
        let view = ImageView::from_slice(&data, 60, 25).unwrap();
        let sampler = TemplateSampler::new(view, 1);
        for level in 0..2 {
            for angle_deg in [0.0, 17.0, 45.0, 90.0, -133.0] {
                for scale in [0.7, 1.0, 1.4] {
                    let pose = Pose { angle_deg, scale };
                    let plan = sampler.plan::<u8>(level, pose).unwrap();
                    let offsets = offsets(&sampler, &plan, level);
                    let n = offsets.len() as f64;
                    let mean = offsets
                        .iter()
                        .fold((0.0, 0.0), |m, o| (m.0 + o.0 / n, m.1 + o.1 / n));
                    assert!(
                        mean.0.abs() < 0.5 && mean.1.abs() < 0.5,
                        "level {level}, {pose:?}: {mean:?}"
                    );
                    let area = 1500.0 * scale * scale / f64::from(1 << (2 * level));
                    assert!(
                        n < area * 1.05 && n > area * 0.7,
                        "level {level}, {pose:?}: {n} pixels, expected about {area}"
                    );
                }
            }
        }
    }
}
