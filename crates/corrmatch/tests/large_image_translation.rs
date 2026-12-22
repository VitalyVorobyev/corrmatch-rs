//! Regression: ZNCC window statistics in `f32`.
//!
//! The summed-area tables used to be `f32`, whose rounding on images of about a
//! megapixel or more swamped the window variance, so that even an exact crop of
//! the image was not found. The kernels had the same defect per window.

use corrmatch::{
    CompileConfig, CompileConfigNoRot, CompiledTemplate, ImageView, MatchConfig, Matcher,
    RotationMode, Template,
};

/// Bilinearly interpolated random grid: texture that survives 2x2 box
/// downsampling, unlike per-pixel noise.
fn smooth_texture(width: usize, height: usize, amplitude: f32) -> Vec<u8> {
    const CELL: usize = 24;
    let grid_width = width / CELL + 2;
    let mut state = 12345u64;
    let grid: Vec<f32> = (0..grid_width * (height / CELL + 2))
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % 1000) as f32 / 1000.0
        })
        .collect();
    let at = |i: usize, j: usize| grid[j * grid_width + i];
    (0..height)
        .flat_map(|y| (0..width).map(move |x| (x, y)))
        .map(|(x, y)| {
            let (i, j) = (x / CELL, y / CELL);
            let fx = (x % CELL) as f32 / CELL as f32;
            let fy = (y % CELL) as f32 / CELL as f32;
            let top = at(i, j) * (1.0 - fx) + at(i + 1, j) * fx;
            let bottom = at(i, j + 1) * (1.0 - fx) + at(i + 1, j + 1) * fx;
            (80.0 + amplitude * (top * (1.0 - fy) + bottom * fy)) as u8
        })
        .collect()
}

#[test]
fn exact_crop_is_found_in_large_images() {
    let (width, height, side) = (1024usize, 1024usize, 64usize);

    for amplitude in [160.0f32, 10.0] {
        let image = smooth_texture(width, height, amplitude);
        let view = ImageView::from_slice(&image, width, height).unwrap();
        for k in [0usize, 3] {
            let (x0, y0) = (width - 131 - 17 * k, height - 97 - 23 * k);
            let crop: Vec<u8> = image
                .chunks_exact(width)
                .skip(y0)
                .take(side)
                .flat_map(|row| &row[x0..x0 + side])
                .copied()
                .collect();
            let template = Template::new(crop, side, side).unwrap();
            let compiled =
                CompiledTemplate::compile_unrotated(&template, CompileConfigNoRot::default())
                    .unwrap();
            let found = Matcher::new(compiled).match_image(view).unwrap();

            assert!(
                (found.x - x0 as f32).abs() < 0.5 && (found.y - y0 as f32).abs() < 0.5,
                "amplitude {amplitude}: found ({}, {}), expected ({x0}, {y0})",
                found.x,
                found.y
            );
            assert!(found.score > 0.99, "amplitude {amplitude}: {}", found.score);
        }
    }
}

/// With the default depth of 6 a 64x64 template used to shrink to 4x4 when
/// rotated, and the search returned a wrong place.
#[test]
fn rotated_template_is_found_with_default_depth() {
    let (size, side) = (384usize, 64usize);
    let image = smooth_texture(size, size, 160.0);
    let view = ImageView::from_slice(&image, size, size).unwrap();
    let (cx, cy) = (230.5f32, 151.5f32);
    let half = (side as f32 - 1.0) / 2.0;

    for angle in [22.5f32, 90.0] {
        // The template is what the image shows when turned back by `angle`.
        let (sin, cos) = angle.to_radians().sin_cos();
        let crop: Vec<u8> = (0..side * side)
            .map(|i| {
                let (u, v) = ((i % side) as f32 - half, (i / side) as f32 - half);
                let (x, y) = (cx + cos * u - sin * v, cy + sin * u + cos * v);
                let (x0, y0) = (x.floor() as usize, y.floor() as usize);
                let (fx, fy) = (x - x0 as f32, y - y0 as f32);
                let at = |dx: usize, dy: usize| f32::from(image[(y0 + dy) * size + x0 + dx]);
                let top = at(0, 0) * (1.0 - fx) + at(1, 0) * fx;
                let bottom = at(0, 1) * (1.0 - fx) + at(1, 1) * fx;
                (top * (1.0 - fy) + bottom * fy).round() as u8
            })
            .collect();
        let template = Template::new(crop, side, side).unwrap();
        let compiled =
            CompiledTemplate::compile_rotated(&template, CompileConfig::default()).unwrap();
        let mut cfg = MatchConfig::default();
        cfg.rotation = RotationMode::Enabled;
        let found = Matcher::new(compiled)
            .with_config(cfg)
            .match_image(view)
            .unwrap();

        assert!(
            (found.x + half - cx).abs() < 1.0
                && (found.y + half - cy).abs() < 1.0
                && (found.angle_deg - angle).abs() < 2.6,
            "{angle} deg: {found:?}"
        );
    }
}

/// An exact crop must score 1. With `f32` window sums, low-contrast windows
/// scored anywhere from 0.2 to 2.4.
#[test]
fn exact_crop_scores_one_on_low_contrast_windows() {
    // Small image: this is an exhaustive scan and CI runs it in debug builds.
    let (width, height) = (96usize, 96usize);
    let (x0, y0) = (21usize, 17usize);
    let image: Vec<u8> = (0..height)
        .flat_map(|y| (0..width).map(move |x| (x, y)))
        .map(|(x, y)| 230 + (((x / 7) * 5 + (y / 5) * 3 + x * y / 97) % 5) as u8)
        .collect();
    let view = ImageView::from_slice(&image, width, height).unwrap();

    for side in [32usize, 64] {
        let crop: Vec<u8> = image
            .chunks_exact(width)
            .skip(y0)
            .take(side)
            .flat_map(|row| &row[x0..x0 + side])
            .copied()
            .collect();
        let template = Template::new(crop, side, side).unwrap();

        for rotation in [RotationMode::Disabled, RotationMode::Enabled] {
            let compiled = match rotation {
                RotationMode::Disabled => {
                    let mut cfg = CompileConfigNoRot::default();
                    cfg.max_levels = 1;
                    CompiledTemplate::compile_unrotated(&template, cfg).unwrap()
                }
                _ => {
                    let mut cfg = CompileConfig::default();
                    cfg.max_levels = 1;
                    cfg.coarse_step_deg = 90.0;
                    cfg.min_step_deg = 90.0;
                    CompiledTemplate::compile_rotated(&template, cfg).unwrap()
                }
            };
            let mut cfg = MatchConfig::default();
            cfg.rotation = rotation;
            cfg.max_image_levels = 1;
            let found = Matcher::new(compiled)
                .with_config(cfg)
                .match_image(view)
                .unwrap();

            assert!(
                (found.score - 1.0).abs() < 1e-2,
                "side {side} {rotation:?}: score {}",
                found.score
            );
        }
    }
}
