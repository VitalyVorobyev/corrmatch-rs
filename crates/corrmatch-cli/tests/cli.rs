//! Runs the binary the way a user would.

use corrmatch_cli::{Config, Output};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::{Command, Output as ProcessOutput};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn corrmatch(args: &[&str]) -> ProcessOutput {
    Command::new(env!("CARGO_BIN_EXE_corrmatch-cli"))
        .args(args)
        .current_dir(repo_root())
        .output()
        .unwrap()
}

/// Writes `config` to a temporary file unique to `name` and runs it.
fn run_config(name: &str, config: &Value) -> ProcessOutput {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("{name}.json"));
    std::fs::write(&path, config.to_string()).unwrap();
    corrmatch(&["--config", path.to_str().unwrap()])
}

#[test]
fn example_configuration_finds_the_template() {
    let example = corrmatch(&["--print-example"]).stdout;
    let config: Config = serde_json::from_slice(&example).unwrap();
    assert_eq!(config.top_k, 3);

    let out = corrmatch(&["--config", "crates/corrmatch-cli/config.example.json"]);
    assert!(out.status.success(), "{out:?}");
    let output: Output = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!((output.template_width, output.template_height), (80, 60));
    let best = output.matches[0];
    assert!((best.x - 24.0).abs() < 0.5 && (best.y - 86.0).abs() < 0.5);
    assert!((best.angle_deg - 22.5).abs() < 0.5);
}

#[test]
fn result_can_be_written_to_a_file() {
    let target = Path::new(env!("CARGO_TARGET_TMPDIR")).join("written_result.json");
    let _ = std::fs::remove_file(&target);
    let out = run_config(
        "written",
        &json!({
            "image_path": "synthetic_cases/negative_no_match/image.png",
            "template_path": "synthetic_cases/negative_no_match/template.png",
            "output_path": target,
            "match": { "min_score": 0.9 },
        }),
    );
    assert!(out.status.success(), "{out:?}");
    assert!(out.stdout.is_empty());
    let output: Output = serde_json::from_slice(&std::fs::read(&target).unwrap()).unwrap();
    assert!(output.matches.is_empty());
}

#[test]
fn mistakes_are_reported() {
    let base = json!({ "image_path": "missing.png", "template_path": "missing.png" });
    let with = |key: &str, value: Value| {
        let mut config = base.clone();
        config[key] = value;
        config
    };
    for (name, config, expected) in [
        ("missing", base.clone(), "missing.png"),
        ("unknown", with("topk", json!(1)), "unknown field `topk`"),
        ("zero", with("top_k", json!(0)), "top_k"),
        ("no_paths", json!({}), "missing field `image_path`"),
    ] {
        let out = run_config(name, &config);
        let message = String::from_utf8(out.stderr).unwrap();
        assert!(!out.status.success());
        assert!(message.contains(expected), "{name}: {message}");
    }
    assert!(!corrmatch(&["--config", "missing.json"]).status.success());
}

#[test]
fn schema_is_valid_json() {
    let schema: Value = serde_json::from_slice(&corrmatch(&["--print-schema"]).stdout).unwrap();
    assert_eq!(schema["title"], "Config");
}
