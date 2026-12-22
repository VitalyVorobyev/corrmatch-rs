//! Native tests of the request layer behind the JavaScript functions.

use corrmatch_wasm::request::{
    default_config_json, match_region, match_template, parse_config, MatchResponse,
};
use serde_json::{json, Value};
use std::path::PathBuf;

/// A template and an image holding it rotated clockwise about `center`, both
/// sampled from one analytic pattern, so that the ground truth does not depend
/// on the library's own rotation code.
struct Scene {
    image: Vec<u8>,
    template: Vec<u8>,
}

const WIDTH: usize = 240;
const HEIGHT: usize = 200;

fn pattern(u: f64, v: f64) -> u8 {
    let value = 128.0
        + 55.0 * (0.21 * u + 0.05 * v).sin()
        + 40.0 * (0.17 * v - 0.09 * u).cos()
        + 20.0 * (0.11 * (u + 2.0 * v)).sin()
        + 0.8 * u;
    value.round().clamp(0.0, 255.0) as u8
}

fn scene(tw: usize, th: usize, center: (f64, f64), angle_deg: f64) -> Scene {
    let (half_u, half_v) = ((tw as f64 - 1.0) / 2.0, (th as f64 - 1.0) / 2.0);
    let (sin, cos) = angle_deg.to_radians().sin_cos();
    let template = (0..th)
        .flat_map(|j| (0..tw).map(move |i| pattern(i as f64 - half_u, j as f64 - half_v)))
        .collect();
    let image = (0..HEIGHT)
        .flat_map(|y| (0..WIDTH).map(move |x| (x, y)))
        .map(|(x, y)| {
            let (dx, dy) = (x as f64 - center.0, y as f64 - center.1);
            // Inverse of a clockwise (y down) rotation.
            let (u, v) = (cos * dx + sin * dy, -sin * dx + cos * dy);
            if u.abs() <= half_u + 0.5 && v.abs() <= half_v + 0.5 {
                pattern(u, v)
            } else {
                (90 + (x * 7 + y * 3) % 23) as u8
            }
        })
        .collect();
    Scene { image, template }
}

fn config(rotation: &str) -> String {
    json!({ "match": { "rotation": rotation } }).to_string()
}

fn run(scene: &Scene, tw: usize, th: usize, config: &str) -> Result<MatchResponse, String> {
    let out = match_template(&scene.image, WIDTH, HEIGHT, &scene.template, tw, th, config)?;
    Ok(serde_json::from_str(&out).unwrap())
}

#[test]
fn center_is_the_template_centre_and_angles_are_clockwise() {
    // Odd and even sizes: the centre is on a pixel centre or between two.
    for (tw, th) in [(48usize, 48usize), (47, 33), (48, 33), (47, 32)] {
        let center = (
            101.0 + (tw as f64 - 1.0) / 2.0 % 1.0,
            97.0 + (th as f64 - 1.0) / 2.0 % 1.0,
        );
        for angle in [0.0, 22.5, 90.0, -37.0, 173.0] {
            let rotation = if angle == 0.0 { "disabled" } else { "enabled" };
            let response = run(&scene(tw, th, center, angle), tw, th, &config(rotation)).unwrap();
            let found = response.matches[0];
            let context = format!("{tw}x{th} at {angle} deg: {found:?}, truth {center:?}");

            // The parabolic sub-pixel fit is biased by up to ~0.3 px on these
            // windows; a half-pixel convention error would still fail.
            assert!(
                (f64::from(found.center_x) - center.0).abs() < 0.35,
                "{context}"
            );
            assert!(
                (f64::from(found.center_y) - center.1).abs() < 0.35,
                "{context}"
            );
            let turn = (f64::from(found.angle_deg) - angle + 180.0).rem_euclid(360.0) - 180.0;
            // One step of the finest angle grid (10 deg / 4): the coarse-to-fine
            // angle search can stop a step short, notably near 90 deg on
            // non-square templates.
            assert!(turn.abs() <= 2.6, "{context}");
            assert!(
                (found.center_x - found.x - (tw as f32 - 1.0) / 2.0).abs() < 1e-4,
                "{context}"
            );
            assert!(
                (found.center_y - found.y - (th as f32 - 1.0) / 2.0).abs() < 1e-4,
                "{context}"
            );
        }
    }
}

#[test]
fn region_matches_the_same_template_passed_as_a_buffer() {
    let image = scene(48, 40, (120.5, 100.5), 0.0).image;
    let (x, y, w, h) = (90usize, 70usize, 48usize, 40usize);
    let crop: Vec<u8> = image
        .chunks(WIDTH)
        .skip(y)
        .take(h)
        .flat_map(|row| &row[x..x + w])
        .copied()
        .collect();
    let region = [x as f64, y as f64, w as f64, h as f64];
    let config = config("disabled");

    let from_region = match_region(&image, WIDTH, HEIGHT, region, &config).unwrap();
    let from_buffer = match_template(&image, WIDTH, HEIGHT, &crop, w, h, &config).unwrap();

    assert_eq!(from_region, from_buffer);
    let response: MatchResponse = serde_json::from_str(&from_region).unwrap();
    assert!((response.matches[0].x - x as f32).abs() < 0.25);
    assert!((response.matches[0].y - y as f32).abs() < 0.25);
    assert_eq!((response.template_width, response.template_height), (w, h));
}

#[test]
fn a_small_region_matches_with_the_default_config() {
    let image = scene(48, 33, (101.5, 97.0), 0.0).image;
    let out = match_region(&image, WIDTH, HEIGHT, [90.0, 85.0, 40.0, 30.0], "{}").unwrap();
    let found = serde_json::from_str::<MatchResponse>(&out).unwrap().matches[0];
    assert!((found.x - 90.0).abs() < 0.35, "{found:?}");
    assert!((found.y - 85.0).abs() < 0.35, "{found:?}");
    assert!(found.score > 0.99, "{found:?}");
}

#[test]
fn default_config_round_trips_exactly() {
    let text = default_config_json().unwrap();
    let document: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(document["match"]["min_score"], Value::Null);
    assert_eq!(document["match"]["metric"], "zncc");
    assert_eq!(document["match"]["rotation"], "disabled");
    assert_eq!(document["top_k"], 1);

    let parsed = parse_config(&text).unwrap();
    assert_eq!(parsed.matching.min_score, f32::NEG_INFINITY);
    assert_eq!(serde_json::to_string(&parsed).unwrap(), text);
    assert_eq!(
        parse_config("{}").unwrap().matching.min_score,
        f32::NEG_INFINITY
    );
}

#[test]
fn bad_configs_are_rejected_with_a_message() {
    for (config, expected) in [
        ("", "invalid config"),
        (r#"{"topk": 1}"#, "unknown field `topk`"),
        (r#"{"compile": {"levels": 1}}"#, "unknown field `levels`"),
        (r#"{"match": {"metrics": 1}}"#, "unknown field `metrics`"),
        (r#"{"match": {"metric": "ncc"}}"#, "unknown variant `ncc`"),
        (
            r#"{"match": {"parallel": true}}"#,
            "match.parallel is not supported",
        ),
        (r#"{"match": {"beam_width": 0}}"#, "beam_width"),
        (r#"{"match": {"min_score": 1e39}}"#, "min_score"),
        (
            r#"{"match": {"per_angle_topk": 4000000000}}"#,
            "match.per_angle_topk",
        ),
        (r#"{"top_k": 0}"#, "top_k"),
        (r#"{"top_k": 1000000000}"#, "top_k"),
        (r#"{"compile": {"max_levels": 0}}"#, "max_levels"),
        (r#"{"compile": {"min_step_deg": 1e-30}}"#, "min_step_deg"),
        (
            r#"{"compile": {"coarse_step_deg": 1e39}}"#,
            "coarse_step_deg",
        ),
    ] {
        let message = parse_config(config).unwrap_err();
        assert!(message.contains(expected), "{config}: {message}");
    }
}

#[test]
fn bad_inputs_are_rejected_with_a_message() {
    let image = scene(16, 16, (50.5, 50.5), 0.0).image;
    let template = &scene(16, 16, (50.5, 50.5), 0.0).template;
    let expect = |result: Result<String, String>, expected: &str| {
        let message = result.unwrap_err();
        assert!(message.contains(expected), "{message}");
    };

    expect(
        match_template(&image[1..], WIDTH, HEIGHT, template, 16, 16, "{}"),
        "image: expected 48000 bytes",
    );
    expect(
        match_template(&image, WIDTH, HEIGHT, template, 16, 15, "{}"),
        "template: expected 240 bytes",
    );
    expect(
        match_template(&image, 0, HEIGHT, template, 16, 16, "{}"),
        "must be > 0",
    );
    expect(
        match_template(&image, usize::MAX, 2, template, 16, 16, "{}"),
        "too large",
    );
    expect(
        match_template(&template[..], 16, 16, &image, WIDTH, HEIGHT, "{}"),
        "larger than the image",
    );
    expect(
        match_template(&image, WIDTH, HEIGHT, &[7; 256], 16, 16, "{}"),
        "degenerate template",
    );
    for (region, expected) in [
        ([-1.0, 0.0, 8.0, 8.0], "non-negative integers"),
        ([0.5, 0.0, 8.0, 8.0], "non-negative integers"),
        ([0.0, f64::NAN, 8.0, 8.0], "non-negative integers"),
        ([0.0, 0.0, f64::INFINITY, 8.0], "non-negative integers"),
        ([0.0, 0.0, 0.0, 8.0], "must be > 0"),
        ([233.0, 0.0, 8.0, 8.0], "does not lie inside"),
        ([0.0, 0.0, 8.0, 1e300], "does not lie inside"),
    ] {
        expect(match_region(&image, WIDTH, HEIGHT, region, "{}"), expected);
    }
    let big = vec![0u8; 1024 * 1024];
    let mut texture = big.clone();
    for (i, value) in texture.iter_mut().enumerate() {
        *value = (i * 31 % 251) as u8;
    }
    expect(
        match_region(
            &texture,
            1024,
            1024,
            [0.0, 0.0, 512.0, 512.0],
            r#"{"match": {"rotation": "enabled", "max_image_levels": 1}}"#,
        ),
        "rotation search too large",
    );
}

#[test]
fn no_match_above_the_threshold_is_an_empty_list() {
    let scene = scene(32, 32, (100.5, 90.5), 0.0);
    let response = run(&scene, 32, 32, r#"{"match": {"min_score": 2.0}}"#).unwrap();
    assert!(response.matches.is_empty());
}

#[test]
fn degenerate_sizes_never_panic() {
    let texture = |n: usize| -> Vec<u8> { (0..n).map(|i| (i * 89 % 251) as u8).collect() };
    let configs = [
        r#"{}"#,
        r#"{"top_k": 5, "match": {"metric": "ssd", "nms_radius": 0}}"#,
        r#"{"match": {"rotation": "enabled"}}"#,
        r#"{"match": {"rotation": "enabled", "metric": "ssd", "roi_radius": 0}}"#,
    ];
    let sizes = [1usize, 2, 3, 4, 7, 16];
    for w in sizes {
        for h in sizes {
            for tw in sizes.into_iter().filter(|&tw| tw <= w) {
                for th in sizes.into_iter().filter(|&th| th <= h) {
                    for config in configs {
                        // Ok or Err are both fine; a panic fails the test.
                        let _ = match_template(
                            &texture(w * h),
                            w,
                            h,
                            &texture(tw * th),
                            tw,
                            th,
                            config,
                        );
                    }
                }
            }
        }
    }
}

fn case_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../synthetic_cases")
}

fn read_json(path: PathBuf) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Cases of `synthetic_cases/manifest.json` (PNGs are stored with Git LFS).
#[test]
fn synthetic_cases_match_their_ground_truth() {
    let manifest = read_json(case_dir().join("manifest.json"));
    for id in ["clean_translation", "rotation_fine_22_5deg"] {
        let entry = manifest["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|case| case["case_id"] == id)
            .unwrap();
        let file = |key: &str| case_dir().join(entry[key].as_str().unwrap());
        let load = |key: &str| {
            image::open(file(key))
                .expect("readable PNG (run `git lfs pull`)")
                .into_luma8()
        };
        let (image, template) = (load("image"), load("template"));
        let cli = read_json(file("cli_config"));
        let config = json!({
            "compile": cli["compile"],
            "match": cli["match"],
            "top_k": cli["topk"],
        });
        let out = match_template(
            image.as_raw(),
            image.width() as usize,
            image.height() as usize,
            template.as_raw(),
            template.width() as usize,
            template.height() as usize,
            &config.to_string(),
        )
        .unwrap();
        let found = serde_json::from_str::<MatchResponse>(&out).unwrap().matches[0];
        let truth = &read_json(file("meta"))["instances"][0];
        let value = |key: &str| truth[key].as_f64().unwrap();

        assert!(
            (f64::from(found.x) - value("x")).abs() < 1.0,
            "{id}: {found:?}"
        );
        assert!(
            (f64::from(found.y) - value("y")).abs() < 1.0,
            "{id}: {found:?}"
        );
        assert!(
            (f64::from(found.angle_deg) - value("angle_deg")).abs() < 2.0,
            "{id}: {found:?}"
        );
        assert!(found.score > 0.95, "{id}: {found:?}");
    }
}
