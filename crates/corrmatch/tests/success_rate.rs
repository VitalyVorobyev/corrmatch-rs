//! How often does the default configuration find the right place?
//!
//! Each trial cuts a template from a clean scene and searches for it in a noisy
//! rendering of the same scene. The trials are deterministic.

mod common;

use common::{crop, quantize, render, std_dev, transform_about, Rng, SCENES};
use corrmatch::{
    CompileConfig, ImageView, MatchConfig, Matcher, RotationSearch, ScaleSearch, Template,
};

const NOISE: f32 = 4.0;

/// Picks template corners with enough contrast to be findable.
fn pick(
    rng: &mut Rng,
    image: &[u8],
    size: usize,
    w: usize,
    h: usize,
    margin: usize,
) -> (usize, usize) {
    loop {
        let x = margin + rng.below(size - w - 2 * margin + 1);
        let y = margin + rng.below(size - h - 2 * margin + 1);
        if std_dev(&crop(image, size, x, y, w, h)) >= 12.0 {
            return (x, y);
        }
    }
}

#[test]
fn translation_defaults_find_the_template() {
    const SIZE: usize = 512;
    const TRIALS: usize = 30;
    let mut report = String::new();
    let (mut found, mut total) = (0, 0);
    let mut shifts = Vec::new();
    for scene in SCENES {
        let clean = render(scene, SIZE, SIZE, 1);
        let reference = quantize(&clean, 0.0, 0);
        for (w, h) in [
            (48, 48),
            (64, 64),
            (96, 96),
            (128, 128),
            (160, 24),
            (32, 32),
        ] {
            let mut rng = Rng::new(5);
            let mut hits = 0;
            for trial in 0..TRIALS {
                let (x, y) = pick(&mut rng, &reference, SIZE, w, h, 0);
                let noisy = quantize(&clean, NOISE, 100 + trial as u64);
                let template = Template::new(crop(&reference, SIZE, x, y, w, h), w, h).unwrap();
                let compiled = template.compile(&CompileConfig::default()).unwrap();
                let view = ImageView::from_slice(&noisy, SIZE, SIZE).unwrap();
                let m = Matcher::new(compiled, MatchConfig::default())
                    .unwrap()
                    .best_match(view)
                    .unwrap()
                    .unwrap();
                let shift = (m.x - x as f32).abs().max((m.y - y as f32).abs());
                if shift <= 1.0 {
                    hits += 1;
                    shifts.push(shift);
                }
            }
            report += &format!("{scene:?} {w}x{h}: {hits}/{TRIALS}\n");
            found += hits;
            total += TRIALS;
        }
    }
    shifts.sort_by(f32::total_cmp);
    let (median, worst) = (shifts[found / 2], shifts[found - 1]);
    println!("{report}{found}/{total}, shift median {median:.3}, worst {worst:.3} px");
    assert!(found * 100 >= total * 99, "{report}{found}/{total}");
}

#[test]
fn rotation_defaults_find_the_template() {
    const SIZE: usize = 320;
    const TRIALS: usize = 8;
    let mut report = String::new();
    let (mut found, mut total) = (0, 0);
    let (mut worst_angle, mut worst_shift) = (0.0f32, 0.0f32);
    for scene in SCENES {
        let clean = render(scene, SIZE, SIZE, 2);
        let reference = quantize(&clean, 0.0, 0);
        for (w, h) in [(48, 48), (64, 64), (96, 96), (96, 32)] {
            let mut rng = Rng::new(6);
            let mut hits = 0;
            for trial in 0..TRIALS {
                let (x, y) = pick(&mut rng, &reference, SIZE, w, h, 16);
                let angle = 360.0 * rng.unit() - 180.0;
                let cx = x as f32 + (w as f32 - 1.0) / 2.0;
                let cy = y as f32 + (h as f32 - 1.0) / 2.0;
                let turned = transform_about(&clean, SIZE, SIZE, cx, cy, angle, 1.0);
                let noisy = quantize(&turned, NOISE, 200 + trial as u64);
                let template = Template::new(crop(&reference, SIZE, x, y, w, h), w, h).unwrap();
                let compile = CompileConfig::default().with_rotation(RotationSearch::default());
                let compiled = template.compile(&compile).unwrap();
                let cfg = MatchConfig::default().with_parallel(cfg!(feature = "rayon"));
                let view = ImageView::from_slice(&noisy, SIZE, SIZE).unwrap();
                let m = Matcher::new(compiled, cfg)
                    .unwrap()
                    .best_match(view)
                    .unwrap()
                    .unwrap();
                let shift = (m.x - x as f32).abs().max((m.y - y as f32).abs());
                let turn = (m.angle_deg - angle + 540.0).rem_euclid(360.0) - 180.0;
                if shift <= 1.0 && turn.abs() <= 1.0 {
                    hits += 1;
                    worst_angle = worst_angle.max(turn.abs());
                    worst_shift = worst_shift.max(shift);
                } else {
                    report +=
                        &format!("  miss {scene:?} {w}x{h} at {angle:.1}: {m:?}, want {x},{y}\n");
                }
            }
            report += &format!("{scene:?} {w}x{h}: {hits}/{TRIALS}\n");
            found += hits;
            total += TRIALS;
        }
    }
    println!("{report}{found}/{total}, shift {worst_shift:.3} px, angle {worst_angle:.3} deg");
    assert!(found * 100 >= total * 97, "{report}{found}/{total}");
}

#[test]
fn rotation_and_scale_find_the_template() {
    const SIZE: usize = 320;
    const TRIALS: usize = 5;
    let mut report = String::new();
    let (mut found, mut total) = (0, 0);
    let mut worst = (0.0f32, 0.0f32, 0.0f32);
    for scene in SCENES {
        let clean = render(scene, SIZE, SIZE, 3);
        let reference = quantize(&clean, 0.0, 0);
        for (w, h) in [(64, 64), (96, 64)] {
            let mut rng = Rng::new(8);
            for trial in 0..TRIALS {
                let (x, y) = pick(&mut rng, &reference, SIZE, w, h, 32);
                let angle = 40.0 * rng.unit() - 20.0;
                let scale = 0.8 + 0.4 * rng.unit();
                let cx = x as f32 + (w as f32 - 1.0) / 2.0;
                let cy = y as f32 + (h as f32 - 1.0) / 2.0;
                let turned = transform_about(&clean, SIZE, SIZE, cx, cy, angle, scale);
                let noisy = quantize(&turned, NOISE, 300 + trial as u64);
                let template = Template::new(crop(&reference, SIZE, x, y, w, h), w, h).unwrap();
                let compile = CompileConfig::default()
                    .with_rotation(RotationSearch::between(-20.0, 20.0))
                    .with_scale(ScaleSearch::between(0.8, 1.2));
                let compiled = template.compile(&compile).unwrap();
                let cfg = MatchConfig::default().with_parallel(cfg!(feature = "rayon"));
                let view = ImageView::from_slice(&noisy, SIZE, SIZE).unwrap();
                let m = Matcher::new(compiled, cfg)
                    .unwrap()
                    .best_match(view)
                    .unwrap()
                    .unwrap();
                let shift = (m.center_x - cx).abs().max((m.center_y - cy).abs());
                let turn = (m.angle_deg - angle).abs();
                let grow = (m.scale - scale).abs();
                total += 1;
                if shift <= 1.0 && turn <= 1.0 && grow <= 0.02 {
                    found += 1;
                    worst = (worst.0.max(shift), worst.1.max(turn), worst.2.max(grow));
                } else {
                    report += &format!(
                        "  miss {scene:?} {w}x{h}: {m:?}, want {cx},{cy} at {angle:.1} x{scale:.3}\n"
                    );
                }
            }
        }
    }
    println!("{report}{found}/{total}, worst (px, deg, scale) {worst:?}");
    assert!(found * 100 >= total * 95, "{report}{found}/{total}");
}
