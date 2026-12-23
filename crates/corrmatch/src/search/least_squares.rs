//! Least-squares refinement of position, angle and scale.
//!
//! The pixels `I` under the template are explained by the template `T`, sampled
//! where each pixel falls, under a change of lighting:
//! `I = o + g T + a u + b v`, with offset, gain and a linear gradient over the
//! template coordinates `(u, v)`. Linearized in the pose, this adds one column
//! `g ∂T/∂p` per pose parameter `p`, and every iteration solves one small
//! linear system. Only the template is interpolated, never the noisy image.
//!
//! Pixels that do not fit, such as those of an object in front, lose weight.

use crate::bank::PoseAxis;
use crate::image::ImageView;
use crate::pixel::Pixel;
use crate::template::sampler::{Pose, TemplateSampler};

/// Unknowns: offset, gain, gradient (2), and the pose: x, y, angle, scale.
const UNKNOWNS: usize = 8;
const POSE: usize = 4;
/// The unknowns and the image.
const COLUMNS: usize = UNKNOWNS + 1;
const IMAGE: usize = UNKNOWNS;

/// Of larger objects, only about this many evenly spread pixels are used. That
/// is enough for a hundredth of a pixel.
const MAX_PIXELS: f64 = 4096.0;
/// Fewer pixels than this do not determine the unknowns reliably.
const MIN_PIXELS: usize = 4 * UNKNOWNS;
const MAX_ITERATIONS: usize = 20;
/// Iterations stop when no template pixel moves further than this.
const TOLERANCE: f64 = 0.005;
/// Largest distance from the start in pixels, unless a quarter of the template's
/// shorter side is less. If part of the object is hidden, the start can be off
/// by a few pixels.
const REACH: f64 = 5.0;
/// Expected distance from the start, in pixels. It only matters in directions
/// that the template does not determine, such as along stripes.
const EXPECTED_SHIFT: f64 = 0.5;
/// Residuals of this many standard deviations count half.
const HALF_WEIGHT: f64 = 2.0;
/// Template pixels left out at the border, where the gradient is unknown.
const BORDER: f64 = 1.0;

/// Pixels that are summed at once.
const CHUNK: usize = 64;
/// Lanes of these sums. A fixed number makes the result independent of the CPU.
const LANES: usize = 8;
type Column = [f32; CHUNK];

/// Template centre in the image, and the pose there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Placement {
    pub(crate) x: f64,
    pub(crate) y: f64,
    pub(crate) pose: Pose,
}

/// Moves `start` to the best fit nearby, changing the pose along `axes` only.
///
/// Returns `None` if there is none within reach, or if the template is too
/// small or too uniform to tell.
pub(crate) fn refine<P: Pixel>(
    sampler: &TemplateSampler,
    image: ImageView<'_, P>,
    start: Placement,
    axes: &[PoseAxis],
) -> Option<Placement> {
    let (width, height) = sampler.size();
    let radius = 0.5 * (width as f64).hypot(height as f64);
    let reach = REACH.min(0.25 * width.min(height) as f64);
    let mut free = [false; 2];
    for axis in axes {
        free[usize::from(!axis.is_angle())] = true;
    }
    let mut at = start;
    let mut lighting = None;
    for _ in 0..MAX_ITERATIONS {
        let shift = [
            at.x - start.x,
            at.y - start.y,
            radius * (at.pose.angle_deg - start.pose.angle_deg).to_radians(),
            radius * (at.pose.scale / start.pose.scale).ln(),
        ];
        if shift.iter().any(|s| s.abs() > reach) {
            return None;
        }
        let sums = Sums::collect(sampler, image, &at, free, radius, lighting)?;
        let (step, next_lighting) = sums.solve(shift)?;
        lighting = Some(next_lighting);
        at.x += step[0];
        at.y += step[1];
        for axis in axes {
            let kind = usize::from(!axis.is_angle());
            if !free[kind] {
                continue;
            }
            let turned = step[2 + kind] / radius;
            let pose = if axis.is_angle() {
                let angle_deg = at.pose.angle_deg + turned.to_degrees();
                Pose {
                    angle_deg,
                    ..at.pose
                }
            } else {
                let scale = at.pose.scale * turned.exp();
                Pose { scale, ..at.pose }
            };
            // At a limit, continue with this parameter fixed.
            let limited = axis.limited(pose).unwrap_or(at.pose);
            free[kind] = limited == pose;
            at.pose = limited;
        }
        if step.iter().all(|s| s.abs() < TOLERANCE) {
            break;
        }
    }
    Some(at)
}

/// Lighting found by the previous iteration, and the spread of the residuals.
#[derive(Clone, Copy, Debug)]
struct Lighting {
    offset: f64,
    gain: f64,
    gradient: [f64; 2],
    sigma: f64,
}

/// Weighted sums of all products of two columns (upper triangle).
struct Sums {
    products: [[f64; COLUMNS]; COLUMNS],
    /// Weighted sum of the absolute residuals of the previous lighting.
    residuals: f64,
    pixels: usize,
}

/// Template samples for a few pixels.
struct Samples {
    len: usize,
    image: Column,
    u: Column,
    v: Column,
    value: Column,
    du: Column,
    dv: Column,
}

/// What stays the same for all pixels of an iteration.
struct Model {
    /// Sine and cosine divided by the scale.
    sin: f32,
    cos: f32,
    /// Factors of the angle and scale columns, zero if the parameter is fixed.
    /// They turn both into lengths, the shift at the template's corners.
    turn: f32,
    grow: f32,
    per_radius: f32,
    lighting: Option<Lighting>,
}

impl Sums {
    /// Sums over the image pixels that `at` covers.
    fn collect<P: Pixel>(
        sampler: &TemplateSampler,
        image: ImageView<'_, P>,
        at: &Placement,
        free: [bool; 2],
        radius: f64,
        lighting: Option<Lighting>,
    ) -> Option<Self> {
        let (width, height) = sampler.size();
        let (cx, cy) = ((width - 1) as f64 * 0.5, (height - 1) as f64 * 0.5);
        let (half_u, half_v) = (cx - BORDER, cy - BORDER);
        if half_u <= 0.0 || half_v <= 0.0 {
            return None;
        }
        let scale = at.pose.scale;
        let (sin, cos) = at.pose.angle_deg.to_radians().sin_cos();
        let reach_x = (cos.abs() * half_u + sin.abs() * half_v) * scale;
        let reach_y = (sin.abs() * half_u + cos.abs() * half_v) * scale;
        let (sin, cos) = (sin / scale, cos / scale);

        // Every `skip`-th pixel of a row, shifted from row to row by about the
        // golden ratio, covers the object evenly.
        let area = 4.0 * half_u * half_v * scale * scale;
        let skip = ((area / MAX_PIXELS).round() as usize).max(1);
        let row_shift = ((skip as f64 * 0.618).round() as usize).max(1);

        let per_radius = (1.0 / radius) as f32;
        let factor = |free: bool| if free { per_radius } else { 0.0 };
        let model = Model {
            sin: sin as f32,
            cos: cos as f32,
            turn: factor(free[0]),
            grow: factor(free[1]),
            per_radius,
            lighting,
        };
        // Differences to a nearby grey level keep `f32` sums accurate.
        let centre = |v: f64, size: usize| (v.max(0.0) as usize).min(size - 1);
        let level = image
            .get(centre(at.x, image.width()), centre(at.y, image.height()))?
            .to_f32();

        let mut sums = Self {
            products: [[0.0; COLUMNS]; COLUMNS],
            residuals: 0.0,
            pixels: 0,
        };
        let mut samples = Samples::new();
        for y in whole(at.y - reach_y, at.y + reach_y, image.height()) {
            let row = image.row(y)?;
            let dy = y as f64 - at.y;
            // The columns with |u| <= half_u and |v| <= half_v.
            let (mut low, mut high) = (-reach_x, reach_x);
            for (slope, offset, half) in [(cos, sin * dy, half_u), (-sin, cos * dy, half_v)] {
                if slope.abs() > 1e-9 {
                    let (a, b) = ((-half - offset) / slope, (half - offset) / slope);
                    (low, high) = (low.max(a.min(b)), high.min(a.max(b)));
                } else if offset.abs() > half {
                    high = f64::NEG_INFINITY;
                }
            }
            let columns = whole(at.x + low, at.x + high, image.width());
            let first = (y * row_shift + skip - columns.start % skip) % skip;
            for x in columns.skip(first).step_by(skip) {
                let dx = x as f64 - at.x;
                let (u, v) = (cos * dx + sin * dy, cos * dy - sin * dx);
                let i = samples.len;
                samples.image[i] = row[x].to_f32() - level;
                (samples.u[i], samples.v[i]) = (u as f32, v as f32);
                (samples.value[i], samples.du[i], samples.dv[i]) = sampler.smooth(u + cx, v + cy);
                samples.len += 1;
                if samples.len == CHUNK {
                    sums.add(&mut samples, &model);
                }
            }
        }
        sums.add(&mut samples, &model);
        (sums.pixels >= MIN_PIXELS).then_some(sums)
    }

    /// Adds the samples and clears them.
    fn add(&mut self, samples: &mut Samples, model: &Model) {
        let n = std::mem::take(&mut samples.len);
        self.pixels += n;
        let Samples { u, v, du, dv, .. } = &*samples;
        let Model { sin, cos, .. } = *model;
        let ones = |i| f32::from(u8::from(i < n));
        let columns: [Column; COLUMNS] = [
            std::array::from_fn(ones),
            samples.value,
            std::array::from_fn(|i| u[i] * model.per_radius),
            std::array::from_fn(|i| v[i] * model.per_radius),
            std::array::from_fn(|i| sin * dv[i] - cos * du[i]),
            std::array::from_fn(|i| -(sin * du[i] + cos * dv[i])),
            std::array::from_fn(|i| (du[i] * v[i] - dv[i] * u[i]) * model.turn),
            std::array::from_fn(|i| -(du[i] * u[i] + dv[i] * v[i]) * model.grow),
            samples.image,
        ];
        let mut weights: Column = std::array::from_fn(ones);
        if let Some(light) = model.lighting {
            let (offset, gain) = (light.offset as f32, light.gain as f32);
            let [a, b] = light.gradient.map(|g| g as f32);
            let limit = (1.0 / (HALF_WEIGHT * light.sigma)) as f32;
            let residuals: Column = std::array::from_fn(|i| {
                let lit = offset + gain * columns[1][i] + a * columns[2][i] + b * columns[3][i];
                (columns[IMAGE][i] - lit).abs()
            });
            for (weight, residual) in weights.iter_mut().zip(&residuals) {
                *weight /= 1.0 + (residual * limit) * (residual * limit);
            }
            self.residuals += dot(&weights, &residuals);
        }
        for (j, products) in self.products.iter_mut().enumerate() {
            let weighted: Column = std::array::from_fn(|i| weights[i] * columns[j][i]);
            for (product, column) in products.iter_mut().zip(&columns).skip(j) {
                *product += dot(&weighted, column);
            }
        }
    }

    /// Solves for the lighting and the step `(x, y, angle, scale)` in pixels at
    /// the template's corners. `shift` is the distance from the start so far.
    fn solve(
        mut self,
        shift: [f64; UNKNOWNS - POSE],
    ) -> Option<([f64; UNKNOWNS - POSE], Lighting)> {
        let p = &self.products;
        let n = p[0][0];
        let covariance = |j: usize, k: usize| (p[j][k] - p[0][j] * p[0][k] / n) / n;
        let (template, image) = (covariance(1, 1), covariance(IMAGE, IMAGE));
        let gain = covariance(1, IMAGE) / template;
        if !(template > 0.0 && image > 0.0 && gain > 0.0) {
            return None;
        }
        // The variance that the template leaves unexplained tells how much to
        // trust the start in comparison.
        let noise = (image - gain * covariance(1, IMAGE)).max(0.0);
        let trust = noise / (gain * EXPECTED_SHIFT).powi(2);
        for (j, shift) in (POSE..).zip(shift) {
            self.products[j][j] += trust;
            self.products[j][IMAGE] -= trust * gain * shift;
        }
        let q = cholesky(&self.products)?;
        let gain = q[1];
        if gain <= 0.0 {
            return None;
        }
        let sigma = if self.residuals > 0.0 {
            // For a normal distribution, the mean absolute value times 1.25.
            1.25 * self.residuals / n
        } else {
            let explained: f64 = (0..UNKNOWNS).map(|j| q[j] * self.products[j][IMAGE]).sum();
            ((self.products[IMAGE][IMAGE] - explained).max(0.0) / n).sqrt()
        };
        let lighting = Lighting {
            offset: q[0],
            gain,
            gradient: [q[2], q[3]],
            // Without any noise, do not weigh rounding errors.
            sigma: sigma.max(0.01 * image.sqrt()),
        };
        Some((std::array::from_fn(|j| q[POSE + j] / gain), lighting))
    }
}

impl Samples {
    fn new() -> Self {
        let empty = [0.0; CHUNK];
        Self {
            len: 0,
            image: empty,
            u: empty,
            v: empty,
            value: empty,
            du: empty,
            dv: empty,
        }
    }
}

/// The integers in `low..=high` that are below `size`.
fn whole(low: f64, high: f64, size: usize) -> std::ops::Range<usize> {
    // Negative and NaN values become 0 in the conversion.
    let end = ((high + 1.0).floor() as usize).min(size);
    (low.ceil() as usize).min(end)..end
}

fn dot(a: &Column, b: &Column) -> f64 {
    let mut sums = [0.0f32; LANES];
    for (a, b) in a
        .as_chunks::<LANES>()
        .0
        .iter()
        .zip(b.as_chunks::<LANES>().0)
    {
        for ((sum, a), b) in sums.iter_mut().zip(a).zip(b) {
            *sum += a * b;
        }
    }
    sums.iter().map(|&sum| f64::from(sum)).sum()
}

/// Solves the normal equations; the right-hand side is the last column.
///
/// Unknowns whose column is all zero stay zero. Returns `None` if the other
/// columns depend on each other.
fn cholesky(products: &[[f64; COLUMNS]; COLUMNS]) -> Option<[f64; UNKNOWNS]> {
    const DEPENDENT: f64 = 1e-7;
    let mut m = *products;
    for j in 0..UNKNOWNS {
        if products[j][j] == 0.0 {
            continue;
        }
        if m[j][j] <= DEPENDENT * products[j][j] {
            return None;
        }
        let pivot = m[j][j].sqrt();
        m[j][j..].iter_mut().for_each(|v| *v /= pivot);
        let row = m[j];
        for r in j + 1..UNKNOWNS {
            for k in r..COLUMNS {
                m[r][k] -= row[r] * row[k];
            }
        }
    }
    let mut q = [0.0; UNKNOWNS];
    for j in (0..UNKNOWNS).rev() {
        if products[j][j] != 0.0 {
            let known: f64 = (j + 1..UNKNOWNS).map(|k| m[j][k] * q[k]).sum();
            q[j] = (m[j][IMAGE] - known) / m[j][j];
        }
    }
    Some(q)
}
