//! Deterministic synthetic scenes shared by integration tests and benchmarks.
//!
//! Everything derives from a fixed-seed generator implemented here, so a scene
//! never changes when a dependency does.
#![allow(dead_code)]

/// SplitMix64: tiny, seedable, and stable across platforms.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)`.
    pub fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Uniform integer in `[0, end)`.
    pub fn below(&mut self, end: usize) -> usize {
        (self.next_u64() % end as u64) as usize
    }

    /// Approximately standard normal (sum of 12 uniforms).
    pub fn normal(&mut self) -> f32 {
        (0..12).map(|_| self.unit()).sum::<f32>() - 6.0
    }
}

/// Scene families, from hardest (energy at every frequency) to smoothest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scene {
    /// Independent noise per pixel.
    White,
    /// Octaves of value noise with equal amplitude.
    Texture,
    /// Octaves of value noise dominated by large structures.
    Natural,
    /// Flat background with overlapping rectangles and disks.
    Parts,
}

pub const SCENES: [Scene; 4] = [Scene::White, Scene::Texture, Scene::Natural, Scene::Parts];

/// Renders a scene as `f32` intensities in roughly `[0, 255]`.
pub fn render(scene: Scene, width: usize, height: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    match scene {
        Scene::White => (0..width * height)
            .map(|_| 128.0 + 45.0 * rng.normal())
            .collect(),
        Scene::Texture => octaves(width, height, |_| 1.0, &mut rng),
        Scene::Natural => octaves(width, height, |cell| cell as f32, &mut rng),
        Scene::Parts => parts(width, height, &mut rng),
    }
}

fn octaves(width: usize, height: usize, weight: impl Fn(usize) -> f32, rng: &mut Rng) -> Vec<f32> {
    let mut out = vec![0.0f32; width * height];
    let mut power = 0.0f32;
    for cell in [1usize, 2, 4, 8, 16, 32, 64] {
        let grid_width = width / cell + 2;
        let grid: Vec<f32> = (0..grid_width * (height / cell + 2))
            .map(|_| rng.normal())
            .collect();
        let amplitude = weight(cell);
        power += amplitude * amplitude;
        for y in 0..height {
            let (j, fy) = (y / cell, (y % cell) as f32 / cell as f32);
            for x in 0..width {
                let (i, fx) = (x / cell, (x % cell) as f32 / cell as f32);
                let at = |i: usize, j: usize| grid[j * grid_width + i];
                let top = at(i, j) * (1.0 - fx) + at(i + 1, j) * fx;
                let bottom = at(i, j + 1) * (1.0 - fx) + at(i + 1, j + 1) * fx;
                out[y * width + x] += amplitude * (top * (1.0 - fy) + bottom * fy);
            }
        }
    }
    let gain = 55.0 / power.sqrt();
    out.iter().map(|v| 128.0 + gain * v).collect()
}

fn parts(width: usize, height: usize, rng: &mut Rng) -> Vec<f32> {
    let mut out = vec![110.0f32; width * height];
    for _ in 0..width * height / 300 {
        let (cx, cy) = (rng.below(width) as i64, rng.below(height) as i64);
        let (rx, ry) = (2 + rng.below(12) as i64, 2 + rng.below(12) as i64);
        let level = 20.0 + 215.0 * rng.unit();
        let disk = rng.below(2) == 0;
        for y in (cy - ry).max(0)..(cy + ry + 1).min(height as i64) {
            for x in (cx - rx).max(0)..(cx + rx + 1).min(width as i64) {
                let (dx, dy) = ((x - cx) as f32 / rx as f32, (y - cy) as f32 / ry as f32);
                if !disk || dx * dx + dy * dy <= 1.0 {
                    out[y as usize * width + x as usize] = level;
                }
            }
        }
    }
    out
}

/// Quantizes to `u8`, adding Gaussian noise of the given standard deviation.
pub fn quantize(scene: &[f32], sigma: f32, seed: u64) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    scene
        .iter()
        .map(|&v| {
            let noise = if sigma > 0.0 {
                sigma * rng.normal()
            } else {
                0.0
            };
            (v + noise).round().clamp(0.0, 255.0) as u8
        })
        .collect()
}

/// Copies a `width` x `height` window whose top-left corner is `(x0, y0)`.
pub fn crop<T: Copy>(
    image: &[T],
    stride: usize,
    x0: usize,
    y0: usize,
    width: usize,
    height: usize,
) -> Vec<T> {
    image
        .chunks_exact(stride)
        .skip(y0)
        .take(height)
        .flat_map(|row| row[x0..x0 + width].iter().copied())
        .collect()
}

/// Standard deviation of a patch.
pub fn std_dev(patch: &[u8]) -> f32 {
    let n = patch.len() as f32;
    let mean = patch.iter().map(|&v| f32::from(v)).sum::<f32>() / n;
    (patch
        .iter()
        .map(|&v| (f32::from(v) - mean).powi(2))
        .sum::<f32>()
        / n)
        .sqrt()
}

/// Resamples `scene` so that the window `(x0, y0, width, height)` appears in the
/// output rotated by `angle_deg` and scaled by `scale` about its own centre.
///
/// Uses 3x3 supersampling of a bilinear interpolant, so the result does not come
/// from the code under test. Positive angles turn +x towards +y.
#[allow(clippy::too_many_arguments)]
pub fn transform_about(
    scene: &[f32],
    img_width: usize,
    img_height: usize,
    cx: f32,
    cy: f32,
    angle_deg: f32,
    scale: f32,
) -> Vec<f32> {
    let centre = (cx, cy);
    transform(
        scene, img_width, img_height, centre, centre, angle_deg, scale,
    )
}

/// Like [`transform_about`], and moves the point `from` of the scene to `to`.
pub fn transform(
    scene: &[f32],
    img_width: usize,
    img_height: usize,
    from: (f32, f32),
    to: (f32, f32),
    angle_deg: f32,
    scale: f32,
) -> Vec<f32> {
    let (sin, cos) = angle_deg.to_radians().sin_cos();
    let sample = |x: f32, y: f32| {
        let x = x.clamp(0.0, img_width as f32 - 1.001);
        let y = y.clamp(0.0, img_height as f32 - 1.001);
        let (i, j) = (x as usize, y as usize);
        let (fx, fy) = (x - i as f32, y - j as f32);
        let at = |i: usize, j: usize| scene[j * img_width + i];
        (at(i, j) * (1.0 - fx) + at(i + 1, j) * fx) * (1.0 - fy)
            + (at(i, j + 1) * (1.0 - fx) + at(i + 1, j + 1) * fx) * fy
    };
    let mut out = Vec::with_capacity(img_width * img_height);
    for y in 0..img_height {
        for x in 0..img_width {
            let mut sum = 0.0;
            for sy in [-1.0f32, 0.0, 1.0] {
                for sx in [-1.0f32, 0.0, 1.0] {
                    let dx = (x as f32 + sx / 3.0 - to.0) / scale;
                    let dy = (y as f32 + sy / 3.0 - to.1) / scale;
                    sum += sample(from.0 + cos * dx + sin * dy, from.1 - sin * dx + cos * dy);
                }
            }
            out.push(sum / 9.0);
        }
    }
    out
}

/// A scene that is known at every position, not only at the pixels.
pub type Field = Box<dyn Fn(f64, f64) -> f64 + Send + Sync>;

/// Random waves, weaker the shorter they are. The shortest are 3.8 pixels long.
pub fn waves(seed: u64) -> Field {
    use std::f64::consts::TAU;
    let mut rng = Rng::new(seed);
    let mut unit = || f64::from(rng.unit());
    let waves: Vec<[f64; 4]> = (0..60)
        .map(|_| {
            let frequency = 0.05 + 1.6 * unit() * unit();
            let (sin, cos) = (TAU * unit()).sin_cos();
            let amplitude = 1.0 / (0.3 + frequency);
            [frequency * cos, frequency * sin, TAU * unit(), amplitude]
        })
        .collect();
    let power: f64 = waves.iter().map(|w| 0.5 * w[3] * w[3]).sum();
    let gain = 45.0 / power.sqrt();
    Box::new(move |x, y| {
        let sum: f64 = waves
            .iter()
            .map(|[a, b, phase, amplitude]| amplitude * (a * x + b * y + phase).sin())
            .sum();
        128.0 + gain * sum
    })
}

/// Overlapping rectangles and disks around the origin, with edges about one
/// pixel wide.
pub fn shapes(seed: u64) -> Field {
    let mut rng = Rng::new(seed);
    let mut between = |low: f64, high: f64| low + (high - low) * f64::from(rng.unit());
    let shapes: Vec<[f64; 6]> = (0..60)
        .map(|_| {
            [
                between(-70.0, 70.0),
                between(-70.0, 70.0),
                between(3.0, 17.0),
                between(3.0, 17.0),
                between(20.0, 235.0),
                between(0.0, 1.0),
            ]
        })
        .collect();
    Box::new(move |x, y| {
        shapes
            .iter()
            .fold(110.0, |value, [cx, cy, rx, ry, level, kind]| {
                let (dx, dy) = ((x - cx).abs(), (y - cy).abs());
                let outside = if *kind < 0.5 {
                    dx.hypot(dy) - rx
                } else {
                    (dx - rx).max(dy - ry)
                };
                value + (level - value) / (1.0 + (outside / 0.35).exp())
            })
    })
}

/// Pixels of `field` with its origin at `to`, rotated and scaled. Exact up to
/// `f32` rounding.
pub fn observe(
    field: &Field,
    (width, height): (usize, usize),
    to: (f64, f64),
    angle_deg: f64,
    scale: f64,
) -> Vec<f32> {
    let (sin, cos) = angle_deg.to_radians().sin_cos();
    (0..width * height)
        .map(|i| {
            let dx = ((i % width) as f64 - to.0) / scale;
            let dy = ((i / width) as f64 - to.1) / scale;
            field(cos * dx + sin * dy, cos * dy - sin * dx) as f32
        })
        .collect()
}
