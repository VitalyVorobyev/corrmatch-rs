//! Ground-truth cases from `synthetic_cases/`, written by
//! `tools/synth_cases/generate_cases.py`.
#![cfg(all(feature = "image-io", feature = "serde"))]

use corrmatch::io::load_gray_image;
use corrmatch::{CompileConfig, Match, MatchConfig, Matcher, Template};
use serde::de::DeserializeOwned;
use serde::Deserialize;
use std::path::{Path, PathBuf};

const POSITION_TOLERANCE_PX: f32 = 0.25;
const ANGLE_TOLERANCE_DEG: f32 = 0.25;

/// Lowest acceptable score of a match, highest acceptable score of a non-match.
fn score_limit(case_id: &str) -> f32 {
    match case_id {
        "occluded_25pct" => 0.77,
        _ => 0.85,
    }
}

#[derive(Deserialize)]
struct Manifest {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    case_id: String,
    dir: String,
}

#[derive(Deserialize)]
struct Instance {
    x: f32,
    y: f32,
    angle_deg: f32,
}

#[derive(Deserialize)]
struct Truth {
    instances: Vec<Instance>,
}

#[derive(Deserialize)]
struct Config {
    compile: CompileConfig,
    top_k: usize,
}

fn read<T: DeserializeOwned>(path: PathBuf) -> T {
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn errors(found: &Match, truth: &Instance) -> (f32, f32) {
    let shift = (found.x - truth.x).abs().max((found.y - truth.y).abs());
    let turn = (found.angle_deg - truth.angle_deg + 540.0).rem_euclid(360.0) - 180.0;
    (shift, turn.abs())
}

fn run(dir: &Path, case_id: &str) -> Result<(), String> {
    let truth: Truth = read(dir.join("meta.json"));
    let config: Config = read(dir.join("cli_config.json"));
    let load = |name| load_gray_image(dir.join(name)).expect("readable PNG (run `git lfs pull`)");
    let template = Template::from_view(load("template.png").view()).unwrap();
    let compiled = template.compile(&config.compile).unwrap();
    let cfg = MatchConfig::default().with_parallel(cfg!(feature = "rayon"));
    let matcher = Matcher::new(compiled, cfg).unwrap();
    let found = matcher
        .top_matches(load("image.png").view(), config.top_k)
        .unwrap();

    let limit = score_limit(case_id);
    if truth.instances.is_empty() {
        println!("{case_id}: best score {:.3}", found[0].score);
        return (found[0].score < limit)
            .then_some(())
            .ok_or_else(|| format!("unexpected match {:?}", found[0]));
    }
    for instance in &truth.instances {
        let (best, (shift, turn)) = found
            .iter()
            .map(|m| (m, errors(m, instance)))
            .min_by(|a, b| a.1 .0.total_cmp(&b.1 .0))
            .ok_or("nothing found")?;
        println!(
            "{case_id}: {shift:.3} px, {turn:.3} deg, score {:.4}",
            best.score
        );
        if shift > POSITION_TOLERANCE_PX || turn > ANGLE_TOLERANCE_DEG || best.score < limit {
            return Err(format!("{shift:.3} px, {turn:.3} deg off: {best:?}"));
        }
    }
    Ok(())
}

#[test]
fn synthetic_cases_match_their_ground_truth() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../synthetic_cases");
    if !root.exists() {
        // The published crate does not contain the images.
        eprintln!("skipped: {} not found", root.display());
        return;
    }
    let manifest: Manifest = read(root.join("manifest.json"));
    assert!(!manifest.cases.is_empty());
    let failures: Vec<String> = manifest
        .cases
        .iter()
        .filter_map(|case| {
            let error = run(&root.join(&case.dir), &case.case_id).err()?;
            Some(format!("{}: {error}", case.case_id))
        })
        .collect();
    assert!(failures.is_empty(), "{failures:#?}");
}
