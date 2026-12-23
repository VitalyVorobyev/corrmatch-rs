//! Behaviour of the complete search.

mod common;

use common::{crop, quantize, render, transform_about, Scene};
use corrmatch::{
    AngleRange, CompileConfig, CorrMatchError, ImageView, Match, MatchConfig, Matcher, Metric,
    Pixel, Region, RotationSearch, ScaleSearch, Template,
};
use std::sync::Arc;

const SIZE: usize = 240;

fn compile_rotated() -> CompileConfig {
    CompileConfig::default().with_rotation(RotationSearch::default())
}

fn view<P: Pixel>(pixels: &[P], width: usize) -> ImageView<'_, P> {
    ImageView::from_slice(pixels, width, pixels.len() / width).unwrap()
}

fn search<P: Pixel>(
    template: &Template<P>,
    compile: &CompileConfig,
    cfg: MatchConfig,
    image: ImageView<'_, P>,
    k: usize,
) -> Vec<Match> {
    Matcher::new(template.compile(compile).unwrap(), cfg)
        .unwrap()
        .top_matches(image, k)
        .unwrap()
}

/// A scene with a 40x40 object pasted at the given corners.
fn with_copies(corners: &[(usize, usize)]) -> (Vec<u8>, Template) {
    let mut image = quantize(&render(Scene::Natural, SIZE, SIZE, 21), 0.0, 0);
    let object = quantize(&render(Scene::Texture, 40, 40, 22), 0.0, 0);
    for &(x0, y0) in corners {
        for (y, row) in object.as_chunks::<40>().0.iter().enumerate() {
            image[(y0 + y) * SIZE + x0..][..40].copy_from_slice(row);
        }
    }
    (image, Template::new(object, 40, 40).unwrap())
}

fn corners(found: &[Match]) -> Vec<(usize, usize)> {
    let mut corners: Vec<_> = found
        .iter()
        .map(|m| (m.x.round() as usize, m.y.round() as usize))
        .collect();
    corners.sort_unstable();
    corners
}

#[test]
fn exact_copies_score_perfectly() {
    let (image, template) = with_copies(&[(100, 37)]);
    for compile in [CompileConfig::default(), compile_rotated()] {
        for (metric, perfect) in [(Metric::Zncc, 1.0), (Metric::Ssd, 0.0)] {
            let cfg = MatchConfig::default().with_metric(metric);
            let m = search(&template, &compile, cfg, view(&image, SIZE), 1)[0];
            assert!((m.x - 100.0).abs() < 0.05 && (m.y - 37.0).abs() < 0.05);
            assert_eq!((m.center_x - m.x, m.center_y - m.y), (19.5, 19.5));
            assert!(m.angle_deg.abs() < 0.1, "{m:?}");
            assert_eq!((m.scale, m.score), (1.0, perfect));
        }
    }
}

#[test]
fn neighbouring_and_touching_instances_are_all_found() {
    let expected = [(20, 20), (20, 60), (60, 20), (75, 61), (200, 0), (200, 200)];
    let (image, template) = with_copies(&expected);
    let cfg = MatchConfig::default().with_min_score(0.99);
    let found = search(
        &template,
        &CompileConfig::default(),
        cfg.clone(),
        view(&image, SIZE),
        20,
    );
    assert_eq!(corners(&found), expected);
    let found = search(&template, &compile_rotated(), cfg, view(&image, SIZE), 20);
    assert_eq!(corners(&found), expected);
}

#[test]
fn matches_keep_their_minimum_distance() {
    let (image, template) = with_copies(&[(20, 20), (65, 20)]);
    let count = |distance| {
        let cfg = MatchConfig::default()
            .with_min_score(0.99)
            .with_min_distance(distance);
        search(
            &template,
            &CompileConfig::default(),
            cfg,
            view(&image, SIZE),
            9,
        )
        .len()
    };
    assert_eq!((count(44), count(45)), (2, 1));
}

#[test]
fn results_are_sorted_and_limited() {
    let (image, template) = with_copies(&[(20, 20), (120, 130)]);
    let matcher = Matcher::new(
        template.compile(&CompileConfig::default()).unwrap(),
        MatchConfig::default(),
    )
    .unwrap();
    let image = view(&image, SIZE);
    let found = matcher.top_matches(image, 5).unwrap();
    assert_eq!(found.len(), 5);
    assert!(found.windows(2).all(|m| m[0].score >= m[1].score));
    assert_eq!(matcher.best_match(image).unwrap(), Some(found[0]));
    assert!(matcher.top_matches(image, 0).unwrap().is_empty());
}

#[test]
fn nothing_found_is_not_an_error() {
    let (image, template) = with_copies(&[(20, 20)]);
    let compiled = Arc::new(template.compile(&CompileConfig::default()).unwrap());
    let matcher = |cfg| Matcher::new(Arc::clone(&compiled), cfg).unwrap();
    let default = matcher(MatchConfig::default());
    // Too small for the template, flat, and nothing good enough.
    let small = view(&image, SIZE).roi(0, 0, 39, 100).unwrap();
    assert_eq!(default.best_match(small), Ok(None));
    assert_eq!(default.best_match(view(&[7; 4096], 64)), Ok(None));
    let strict = matcher(MatchConfig::default().with_min_score(0.99));
    let elsewhere = view(&image, SIZE).roi(80, 80, 120, 120).unwrap();
    assert_eq!(strict.best_match(elsewhere), Ok(None));
    assert!(strict.best_match(view(&image, SIZE)).unwrap().is_some());
}

#[test]
fn template_as_large_as_the_image() {
    let image = quantize(&render(Scene::Natural, 96, 72, 5), 0.0, 0);
    let template = Template::new(image.clone(), 96, 72).unwrap();
    for compile in [CompileConfig::default(), compile_rotated()] {
        let m = search(
            &template,
            &compile,
            MatchConfig::default(),
            view(&image, 96),
            1,
        )[0];
        assert!(m.x.abs() < 1e-3 && m.y.abs() < 1e-3, "{m:?}");
        assert_eq!(m.score, 1.0);
    }
}

#[test]
fn region_limits_the_search() {
    let copies = [(10, 10), (101, 53), (180, 180)];
    let (image, template) = with_copies(&copies);
    let image = view(&image, SIZE);
    for &(x, y) in &copies {
        // Exactly as large as the object: only one placement is possible.
        for (dx, dy, size) in [(0, 0, 40), (7, 3, 55)] {
            let region = Region::new(x - dx, y - dy, size, size);
            let cfg = MatchConfig::default().with_region(region);
            for compile in [CompileConfig::default(), compile_rotated()] {
                let m = search(&template, &compile, cfg.clone(), image, 1)[0];
                assert_eq!((m.x.round(), m.y.round()), (x as f32, y as f32));
                assert_eq!(m.score, 1.0);
            }
        }
    }
    let cfg = MatchConfig::default().with_region(Region::new(210, 0, 40, 40));
    let matcher = Matcher::new(template.compile(&CompileConfig::default()).unwrap(), cfg).unwrap();
    assert!(matches!(
        matcher.best_match(image),
        Err(CorrMatchError::RoiOutOfBounds { .. })
    ));
}

/// A rotated template may extend beyond its upright bounding box.
#[test]
fn thin_templates_are_found_at_every_angle() {
    let clean = render(Scene::Texture, SIZE, SIZE, 31);
    let (w, h) = (100, 20);
    let (x, y) = (70, 110);
    let template = Template::new(crop(&quantize(&clean, 0.0, 0), SIZE, x, y, w, h), w, h).unwrap();
    let (cx, cy) = (x as f32 + 49.5, y as f32 + 9.5);
    let compiled = Arc::new(template.compile(&compile_rotated()).unwrap());
    let matcher = Matcher::new(compiled, MatchConfig::default()).unwrap();
    for angle in [0.0, 33.0, 90.0, 135.5, -179.8, -90.0, -61.3] {
        let turned = transform_about(&clean, SIZE, SIZE, cx, cy, angle, 1.0);
        let image = quantize(&turned, 2.0, 1);
        let m = matcher.best_match(view(&image, SIZE)).unwrap().unwrap();
        let turn = (m.angle_deg - angle + 540.0).rem_euclid(360.0) - 180.0;
        assert!(
            (m.center_x - cx).abs() < 0.3 && (m.center_y - cy).abs() < 0.3 && turn.abs() < 0.3,
            "{angle}: {m:?}"
        );
        assert!((-180.0..180.0).contains(&m.angle_deg));
    }
}

#[test]
fn objects_are_found_at_the_image_border() {
    let clean = render(Scene::Texture, SIZE, SIZE, 32);
    let reference = quantize(&clean, 0.0, 0);
    let end = SIZE - 48;
    for (x, y) in [(0, 0), (end, 0), (0, end), (end, end), (77, 0)] {
        let template = Template::new(crop(&reference, SIZE, x, y, 48, 48), 48, 48).unwrap();
        for compile in [CompileConfig::default(), compile_rotated()] {
            let image = quantize(&clean, 3.0, 2);
            let m = search(
                &template,
                &compile,
                MatchConfig::default(),
                view(&image, SIZE),
                1,
            )[0];
            assert!(
                (m.x - x as f32).abs() < 0.3 && (m.y - y as f32).abs() < 0.3,
                "{x},{y}: {m:?}"
            );
        }
    }
}

/// Rounding must not hide neighbouring angles, even for steps like 0.3.
#[test]
fn small_angle_steps_reach_their_resolution() {
    let clean = render(Scene::Natural, SIZE, SIZE, 33);
    let template = Template::new(
        crop(&quantize(&clean, 0.0, 0), SIZE, 80, 80, 80, 80),
        80,
        80,
    )
    .unwrap();
    let turned = transform_about(&clean, SIZE, SIZE, 119.5, 119.5, 7.37, 1.0);
    let image = quantize(&turned, 1.0, 1);
    for step in [0.1, 0.2, 0.3, 0.7] {
        let rotation = RotationSearch::between(-20.0, 20.0).with_min_step_deg(step);
        let compile = CompileConfig::default().with_rotation(rotation);
        let m = search(
            &template,
            &compile,
            MatchConfig::default(),
            view(&image, SIZE),
            1,
        )[0];
        assert!((m.angle_deg - 7.37).abs() < 0.1, "step {step}: {m:?}");
    }
}

#[test]
fn angle_ranges_are_respected() {
    let clean = render(Scene::Texture, SIZE, SIZE, 34);
    let template = Template::new(
        crop(&quantize(&clean, 0.0, 0), SIZE, 90, 90, 60, 60),
        60,
        60,
    )
    .unwrap();
    let turned = transform_about(&clean, SIZE, SIZE, 119.5, 119.5, 178.0, 1.0);
    let image = quantize(&turned, 1.0, 1);
    let image = view(&image, SIZE);
    let best = |range: AngleRange, narrowed: Option<AngleRange>| {
        let rotation = RotationSearch::between(range.min_deg, range.max_deg);
        let compile = CompileConfig::default().with_rotation(rotation);
        let mut cfg = MatchConfig::default();
        cfg.angles = narrowed;
        search(&template, &compile, cfg, image, 1)[0]
    };
    let around = AngleRange::new(170.0, 190.0);
    let elsewhere = AngleRange::new(-30.0, 30.0);
    for found in [
        best(around, None),
        best(AngleRange::FULL_TURN, Some(around)),
    ] {
        assert!((found.angle_deg - 178.0).abs() < 0.2, "{found:?}");
        assert!(found.score > 0.95);
    }
    for found in [
        best(elsewhere, None),
        best(AngleRange::FULL_TURN, Some(elsewhere)),
    ] {
        assert!(found.angle_deg.abs() <= 30.01, "{found:?}");
        assert!(found.score < 0.8);
    }
}

/// An object a little outside the range pulls the search towards its angle.
#[test]
fn angle_limits_hold_next_to_an_object() {
    let clean = render(Scene::Natural, SIZE, SIZE, 38);
    let reference = quantize(&clean, 0.0, 0);
    let limits = AngleRange::new(-10.0, 10.0);
    for side in [40, 64, 120] {
        let corner = (SIZE - side) / 2;
        let object = crop(&reference, SIZE, corner, corner, side, side);
        let template = Template::new(object, side, side).unwrap();
        let compiled = Arc::new(template.compile(&compile_rotated()).unwrap());
        let cfg = MatchConfig::default().with_angles(limits);
        let matcher = Matcher::new(compiled, cfg).unwrap();
        for angle in [-18.0, -13.0, 12.0, 14.0, 25.0] {
            let turned = transform_about(&clean, SIZE, SIZE, 119.5, 119.5, angle, 1.0);
            let image = quantize(&turned, 1.0, 1);
            for m in matcher.top_matches(view(&image, SIZE), 5).unwrap() {
                assert!(m.angle_deg.abs() <= 10.001, "{side} at {angle}: {m:?}");
            }
        }
        // An object on the limit is still found, at the right angle.
        let turned = transform_about(&clean, SIZE, SIZE, 119.5, 119.5, 10.0, 1.0);
        let image = quantize(&turned, 1.0, 1);
        let m = matcher.best_match(view(&image, SIZE)).unwrap().unwrap();
        assert!((m.angle_deg - 10.0).abs() < 0.3, "{side}: {m:?}");
        assert!((m.center_x - 119.5).abs() < 0.3, "{side}: {m:?}");
    }
}

/// `MatchConfig::angles` narrows the compiled range and never widens it.
#[test]
fn angle_limits_do_not_extend_the_compiled_range() {
    let clean = render(Scene::Natural, SIZE, SIZE, 39);
    let object = crop(&quantize(&clean, 0.0, 0), SIZE, 90, 90, 60, 60);
    let template = Template::new(object, 60, 60).unwrap();
    let rotation = RotationSearch::between(-10.0, 10.0);
    let compile = CompileConfig::default().with_rotation(rotation);
    let image = quantize(
        &transform_about(&clean, SIZE, SIZE, 119.5, 119.5, 14.0, 1.0),
        1.0,
        1,
    );
    let run = |limits| {
        let cfg = MatchConfig::default().with_angles(limits);
        search(&template, &compile, cfg, view(&image, SIZE), 3)
    };
    let found = run(AngleRange::new(5.0, 30.0));
    assert!(!found.is_empty());
    for m in found {
        assert!((4.999..=10.001).contains(&m.angle_deg), "{m:?}");
    }
    assert!(run(AngleRange::new(12.0, 30.0)).is_empty());
}

/// Before the angle is refined, an imperfect object on the angle grid can score
/// higher than a perfect one between two grid angles.
#[test]
fn best_match_is_the_first_of_the_top_matches() {
    const SIDE: usize = 40;
    let (cx, cy) = (79.5, 119.5);
    for seed in 0..12 {
        let clean = render(Scene::Texture, SIZE, SIZE, 40 + seed);
        let object = crop(&quantize(&clean, 0.0, 0), SIZE, 60, 100, SIDE, SIDE);
        let mut image = quantize(
            &transform_about(&clean, SIZE, SIZE, cx, cy, 2.5, 1.0),
            1.0,
            1,
        );
        let mut rng = common::Rng::new(seed);
        for (y, row) in object.as_chunks::<SIDE>().0.iter().enumerate() {
            for (x, &v) in row.iter().enumerate() {
                let worn = f32::from(v) + 16.0 * rng.normal();
                image[(30 + y) * SIZE + 170 + x] = worn.round().clamp(0.0, 255.0) as u8;
            }
        }
        let template = Template::new(object, SIDE, SIDE).unwrap();
        let compiled = template.compile(&compile_rotated()).unwrap();
        let matcher = Matcher::new(compiled, MatchConfig::default()).unwrap();
        let image = view(&image, SIZE);
        let found = matcher.top_matches(image, 5).unwrap();
        assert_eq!(matcher.best_match(image).unwrap(), Some(found[0]), "{seed}");
    }
}

#[test]
fn refined_matches_keep_their_minimum_distance() {
    let clean = render(Scene::Natural, SIZE, SIZE, 41);
    let object = crop(&quantize(&clean, 0.0, 0), SIZE, 100, 100, 40, 40);
    let template = Template::new(object, 40, 40).unwrap();
    let compiled = Arc::new(template.compile(&compile_rotated()).unwrap());
    let mut pairs = 0;
    for angle in [2.5, 33.3, 71.0, 140.0] {
        let turned = transform_about(&clean, SIZE, SIZE, 119.5, 119.5, angle, 1.0);
        let image = quantize(&turned, 3.0, 1);
        for distance in [1, 2, 4] {
            let mut cfg = MatchConfig::default().with_min_distance(distance);
            cfg.beam_width = 32;
            let matcher = Matcher::new(Arc::clone(&compiled), cfg).unwrap();
            let found = matcher.top_matches(view(&image, SIZE), 20).unwrap();
            for (i, a) in found.iter().enumerate() {
                for b in &found[..i] {
                    let apart = (a.x - b.x).abs().max((a.y - b.y).abs());
                    assert!(apart > distance as f32, "{distance}: {a:?}, {b:?}");
                    pairs += 1;
                }
            }
        }
    }
    assert!(pairs > 100);
}

#[test]
fn scale_is_measured() {
    let clean = render(Scene::Natural, SIZE, SIZE, 35);
    let template = Template::new(
        crop(&quantize(&clean, 0.0, 0), SIZE, 85, 90, 70, 60),
        70,
        60,
    )
    .unwrap();
    let compile = CompileConfig::default().with_scale(ScaleSearch::between(0.5, 2.0));
    let compiled = Arc::new(template.compile(&compile).unwrap());
    let matcher = Matcher::new(compiled, MatchConfig::default()).unwrap();
    for scale in [0.5, 0.73, 1.0, 1.31, 2.0] {
        let scaled = transform_about(&clean, SIZE, SIZE, 119.5, 119.5, 0.0, scale);
        let image = quantize(&scaled, 1.0, 1);
        let m = matcher.best_match(view(&image, SIZE)).unwrap().unwrap();
        assert!(
            (m.scale - scale).abs() < 0.01 && (m.center_x - 119.5).abs() < 0.3,
            "{scale}: {m:?}"
        );
        assert_eq!(m.angle_deg, 0.0);
        let outline = matcher.template().outline(&m);
        assert!((outline[2].0 - outline[0].0 - 70.0 * m.scale).abs() < 1e-3);
    }
}

#[test]
fn pixel_types_agree() {
    let clean = render(Scene::Natural, SIZE, SIZE, 36);
    let bytes = quantize(&clean, 3.0, 1);
    fn run<P: Pixel>(image: &[P]) -> Match {
        let template = Template::new(crop(image, SIZE, 61, 97, 64, 48), 64, 48).unwrap();
        let cfg = MatchConfig::default();
        search(&template, &compile_rotated(), cfg, view(image, SIZE), 1)[0]
    }
    let expected = run(&bytes);
    assert_eq!((expected.x.round(), expected.y.round()), (61.0, 97.0));
    let wide: Vec<u16> = bytes.iter().map(|&v| u16::from(v) * 257).collect();
    let float: Vec<f32> = bytes.iter().map(|&v| f32::from(v) / 255.0 - 0.5).collect();
    for m in [run(&wide), run(&float)] {
        let close = |a: f32, b: f32| (a - b).abs() < 0.02;
        assert!(close(m.x, expected.x) && close(m.y, expected.y), "{m:?}");
        assert!(close(m.angle_deg, expected.angle_deg), "{m:?}");
        assert!((m.score - expected.score).abs() < 1e-3, "{m:?}");
    }
}

#[test]
fn non_finite_images_are_rejected() {
    let template = Template::new((0..400).map(|i| (i % 23) as f32).collect(), 20, 20).unwrap();
    let matcher = Matcher::new(
        template.compile(&CompileConfig::default()).unwrap(),
        MatchConfig::default(),
    )
    .unwrap();
    let mut image = vec![0.5f32; 64 * 64];
    image[100] = f32::INFINITY;
    assert_eq!(
        matcher.best_match(view(&image, 64)),
        Err(CorrMatchError::NonFinitePixel)
    );
}

#[test]
fn stride_does_not_matter() {
    let (image, template) = with_copies(&[(100, 37)]);
    let padded: Vec<u8> = image
        .as_chunks::<SIZE>()
        .0
        .iter()
        .flat_map(|row| row.iter().copied().chain([255; 13]))
        .collect();
    let padded = ImageView::new(&padded, SIZE, SIZE, SIZE + 13).unwrap();
    let run = |image| {
        search(
            &template,
            &compile_rotated(),
            MatchConfig::default(),
            image,
            6,
        )
    };
    assert_eq!(run(padded), run(view(&image, SIZE)));
}

/// Bit-identical, for every metric, pixel type and kind of search.
#[test]
#[cfg(feature = "rayon")]
fn parallel_and_sequential_results_are_identical() {
    fn check<P: Pixel>(image: &[P]) {
        let template = Template::new(crop(image, SIZE, 61, 97, 64, 48), 64, 48).unwrap();
        let posed = compile_rotated().with_scale(ScaleSearch::between(0.9, 1.1));
        for compile in [CompileConfig::default(), compile_rotated(), posed] {
            let compiled = Arc::new(template.compile(&compile).unwrap());
            for metric in [Metric::Zncc, Metric::Ssd] {
                let run = |parallel| {
                    let cfg = MatchConfig::default()
                        .with_metric(metric)
                        .with_parallel(parallel);
                    Matcher::new(Arc::clone(&compiled), cfg)
                        .unwrap()
                        .top_matches(view(image, SIZE), 10)
                        .unwrap()
                };
                let sequential = run(false);
                assert!(sequential.len() > 3);
                assert_eq!(run(true), sequential);
            }
        }
    }
    let bytes = quantize(&render(Scene::Texture, SIZE, SIZE, 37), 5.0, 1);
    check(&bytes);
    check(
        &bytes
            .iter()
            .map(|&v| u16::from(v) * 200)
            .collect::<Vec<_>>(),
    );
    check(
        &bytes
            .iter()
            .map(|&v| f32::from(v).sqrt())
            .collect::<Vec<_>>(),
    );
}
