//! Least-squares refinement of position, angle and scale.
//!
//! The pixels `I` under the template are explained by the template `T`, sampled
//! where each pixel falls, under a change of lighting:
//! `I = o + g T + a u + b v`, with offset, gain and a linear gradient over the
//! template coordinates `(u, v)`. Linearized in the pose, this adds one column
//! `g ∂T/∂p` per pose parameter `p`, and every iteration solves one small
//! linear system. Only the template is interpolated, never the noisy image.
//!
//! Interpolation smooths the template's own noise, most of all halfway between
//! pixels, so plain least squares prefer such places. The noise of `∂T/∂p` and `T`
//! is correlated there. The equations of the pose are therefore weighted with the
//! gradient of the image instead, whose noise is independent of the template's:
//! two-stage least squares, with the image gradient as the instrument.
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
/// The weights change with the pose, which a step does not foresee. With normal
/// noise it is about this factor too short.
const STRETCH: f64 = 1.33;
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
    for iteration in 0..MAX_ITERATIONS {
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
        let (mut step, next_lighting) = sums.solve(shift)?;
        if lighting.is_some() {
            step.iter_mut().for_each(|s| *s *= STRETCH);
        }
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
        // The first iteration has no weights yet.
        if iteration > 0 && step.iter().all(|s| s.abs() < TOLERANCE) {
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

/// Weighted sums of products of two columns.
struct Sums {
    /// Every row is one equation. Those of the pose are weighted with the image
    /// gradient, all others with their own column; of these, only the upper
    /// triangle is filled.
    products: [[f64; COLUMNS]; COLUMNS],
    /// Products of the pose's weights with each other (lower triangle).
    weights: [[f64; UNKNOWNS - POSE]; UNKNOWNS - POSE],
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
    /// Gradient of the image along the template's axes.
    image_du: Column,
    image_dv: Column,
}

/// What stays the same for all pixels of an iteration.
struct Model {
    /// Sine and cosine divided by the scale.
    sin: f32,
    cos: f32,
    /// Square of the scale.
    area: f32,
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
            area: (scale * scale) as f32,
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
            weights: [[0.0; UNKNOWNS - POSE]; UNKNOWNS - POSE],
            residuals: 0.0,
            pixels: 0,
        };
        let mut samples = Samples::new();
        for y in inner(at.y - reach_y, at.y + reach_y, image.height()) {
            let (above, row, below) = (image.row(y - 1)?, image.row(y)?, image.row(y + 1)?);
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
            let columns = inner(at.x + low, at.x + high, image.width());
            let first = (y * row_shift + skip - columns.start % skip) % skip;
            for x in columns.skip(first).step_by(skip) {
                let dx = x as f64 - at.x;
                let (u, v) = (cos * dx + sin * dy, cos * dy - sin * dx);
                let i = samples.len;
                samples.image[i] = row[x].to_f32() - level;
                (samples.u[i], samples.v[i]) = (u as f32, v as f32);
                (samples.value[i], samples.du[i], samples.dv[i]) = sampler.smooth(u + cx, v + cy);
                let near = [above, row, below].map(|r| [r[x - 1], r[x], r[x + 1]]);
                let (gx, gy) = gradient(near.map(|r| r.map(|v| v.to_f32() - level)));
                samples.image_du[i] = model.area * (model.cos * gx + model.sin * gy);
                samples.image_dv[i] = model.area * (model.cos * gy - model.sin * gx);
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
        let Samples { u, v, .. } = &*samples;
        let Model { sin, cos, .. } = *model;
        let ones = |i| f32::from(u8::from(i < n));
        let pose = |du: &Column, dv: &Column| -> [Column; UNKNOWNS - POSE] {
            [
                std::array::from_fn(|i| sin * dv[i] - cos * du[i]),
                std::array::from_fn(|i| -(sin * du[i] + cos * dv[i])),
                std::array::from_fn(|i| (du[i] * v[i] - dv[i] * u[i]) * model.turn),
                std::array::from_fn(|i| -(du[i] * u[i] + dv[i] * v[i]) * model.grow),
            ]
        };
        let [dx, dy, turn, grow] = pose(&samples.du, &samples.dv);
        let columns: [Column; COLUMNS] = [
            std::array::from_fn(ones),
            samples.value,
            std::array::from_fn(|i| u[i] * model.per_radius),
            std::array::from_fn(|i| v[i] * model.per_radius),
            dx,
            dy,
            turn,
            grow,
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
        let weigh = |column: &Column| -> Column { std::array::from_fn(|i| weights[i] * column[i]) };
        for (j, column) in columns.iter().enumerate() {
            if (POSE..IMAGE).contains(&j) {
                continue;
            }
            let weighted = weigh(column);
            for (product, column) in self.products[j].iter_mut().zip(&columns).skip(j) {
                *product += dot(&weighted, column);
            }
        }
        // The scale of these equations does not matter, so they can do without the
        // gain between image and template.
        let equations = pose(&samples.image_du, &samples.image_dv);
        for (j, equation) in equations.iter().enumerate() {
            let weighted = weigh(equation);
            for (product, column) in self.products[POSE + j].iter_mut().zip(&columns) {
                *product += dot(&weighted, column);
            }
            for (product, column) in self.weights[j].iter_mut().zip(&equations).take(j + 1) {
                *product += dot(&weighted, column);
            }
        }
    }

    /// The normal equations of two-stage least squares, `AᵀS⁻¹A`, where `A` holds the
    /// equations and `S` the products of their weights, which is how noise in the
    /// equations correlates. With its own columns as weights, `A` is the result.
    fn normal(&self) -> [[f64; COLUMNS]; UNKNOWNS] {
        const WIDTH: usize = UNKNOWNS + COLUMNS;
        // The rows of `[S | A]`, which elimination turns into `[Lᵀ | L⁻¹A]`.
        let mut m = [[0.0; WIDTH]; UNKNOWNS];
        for (j, row) in m.iter_mut().enumerate() {
            for (k, value) in row[..UNKNOWNS].iter_mut().enumerate() {
                let (low, high) = (j.min(k), j.max(k));
                *value = if low >= POSE {
                    self.weights[high - POSE][low - POSE]
                } else if high >= POSE {
                    self.products[high][low]
                } else {
                    self.products[low][high]
                };
            }
            row[UNKNOWNS..].copy_from_slice(&self.products[j]);
            if j < POSE {
                for k in 0..j {
                    row[UNKNOWNS + k] = self.products[k][j];
                }
            }
        }
        for j in 0..UNKNOWNS {
            let own = if j < POSE {
                self.products[j][j]
            } else {
                self.weights[j - POSE][j - POSE]
            };
            if m[j][j] > DEPENDENT * own {
                eliminate(&mut m, j);
            } else {
                // This equation adds nothing to those above.
                m[j] = [0.0; WIDTH];
            }
        }
        std::array::from_fn(|j| {
            std::array::from_fn(|k| m.iter().map(|r| r[UNKNOWNS + j] * r[UNKNOWNS + k]).sum())
        })
    }

    /// Solves for the lighting and the step `(x, y, angle, scale)` in pixels at
    /// the template's corners. `shift` is the distance from the start so far.
    fn solve(self, shift: [f64; UNKNOWNS - POSE]) -> Option<([f64; UNKNOWNS - POSE], Lighting)> {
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
        let mut normal = self.normal();
        for (j, shift) in (POSE..).zip(shift) {
            normal[j][j] += trust;
            normal[j][IMAGE] -= trust * gain * shift;
        }
        let q = cholesky(&normal)?;
        let gain = q[1];
        if gain <= 0.0 {
            return None;
        }
        let sigma = if self.residuals > 0.0 {
            // For a normal distribution, the mean absolute value times 1.25.
            1.25 * self.residuals / n
        } else {
            noise.sqrt()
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
            image_du: empty,
            image_dv: empty,
        }
    }
}

/// The integers in `low..=high` that have neighbours on both sides in `0..size`.
fn inner(low: f64, high: f64, size: usize) -> std::ops::Range<usize> {
    // Negative and NaN values become 0 in the conversion.
    let end = ((high + 1.0).floor() as usize).min(size.saturating_sub(1));
    (low.ceil() as usize).clamp(1, end.max(1))..end
}

/// Scharr gradient at the middle of 3x3 pixels, per pixel.
fn gradient([a, b, c]: [[f32; 3]; 3]) -> (f32, f32) {
    let across = |low: [f32; 3], high: [f32; 3]| {
        (3.0 * (high[0] - low[0]) + 10.0 * (high[1] - low[1]) + 3.0 * (high[2] - low[2])) / 32.0
    };
    let column = |i: usize| [a[i], b[i], c[i]];
    (across(column(0), column(2)), across(a, c))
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

/// Pivots below this fraction of the diagonal mean that columns depend on each other.
const DEPENDENT: f64 = 1e-7;

/// Divides row `j` by the root of its pivot and removes it from the rows below, in
/// a matrix that is symmetric in its first [`UNKNOWNS`] columns.
fn eliminate<const N: usize>(m: &mut [[f64; N]; UNKNOWNS], j: usize) {
    let pivot = m[j][j].sqrt();
    m[j].iter_mut().skip(j).for_each(|v| *v /= pivot);
    let row = m[j];
    for (r, lower) in m.iter_mut().enumerate().skip(j + 1) {
        for (value, above) in lower.iter_mut().zip(&row).skip(r) {
            *value -= row[r] * above;
        }
    }
}

/// Solves the normal equations; the right-hand side is the last column.
///
/// Unknowns whose column is all zero stay zero. Returns `None` if the other
/// columns depend on each other.
fn cholesky(products: &[[f64; COLUMNS]; UNKNOWNS]) -> Option<[f64; UNKNOWNS]> {
    let mut m = *products;
    for j in 0..UNKNOWNS {
        if products[j][j] == 0.0 {
            continue;
        }
        if m[j][j].is_nan() || m[j][j] <= DEPENDENT * products[j][j] {
            return None;
        }
        eliminate(&mut m, j);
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
