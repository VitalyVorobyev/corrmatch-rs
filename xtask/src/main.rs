//! Workspace task runner. `emit-schemas` writes the JSON Schema of the
//! WebAssembly match request into `schemas/`; the schema ships inside the npm
//! package so a schema-driven form can edit the config. With `--check` it
//! verifies that the committed file matches the current source (CI).

use corrmatch_wasm::request::{
    MatchRequestConfig, MAX_ANGLE_HALF_RANGE_STEPS, MAX_ANGLE_STEP_DEG, MAX_BEAM_WIDTH,
    MAX_PER_ANGLE_TOPK, MAX_TOP_K, MIN_ANGLE_STEP_DEG,
};
use schemars::schema_for;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "usage: cargo xtask emit-schemas [--check]";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let check = match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["emit-schemas"] => false,
        ["emit-schemas", "--check"] => true,
        _ => {
            eprintln!("{USAGE}");
            return ExitCode::FAILURE;
        }
    };
    match emit(check) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}

fn emit(check: bool) -> Result<(), String> {
    // CARGO_MANIFEST_DIR points at xtask/, so its parent is the workspace root.
    let path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../schemas/match_request_config.json");
    let mut text = serde_json::to_string_pretty(&request_schema())
        .map_err(|e| format!("rendering schema: {e}"))?;
    text.push('\n');

    if !check {
        std::fs::write(&path, text).map_err(|e| format!("writing {}: {e}", path.display()))?;
        println!("wrote schemas/match_request_config.json");
        return Ok(());
    }
    match std::fs::read_to_string(&path) {
        Ok(on_disk) if on_disk == text => {
            println!("schema up to date");
            Ok(())
        }
        _ => Err(format!(
            "schema drift: {}; run `cargo xtask emit-schemas` and commit the result",
            path.display()
        )),
    }
}

fn request_schema() -> Value {
    let mut schema = serde_json::to_value(schema_for!(MatchRequestConfig))
        .expect("JsonSchema serialization is infallible");
    add_wasm_limits(&mut schema);
    tidy_schema(&mut schema);
    schema
}

/// Adds the limits the browser build enforces on top of the library's types.
fn add_wasm_limits(schema: &mut Value) {
    let mut set = |pointer: &str, key: &str, value: Value| {
        let node = schema
            .pointer_mut(pointer)
            .and_then(Value::as_object_mut)
            .unwrap_or_else(|| panic!("schema has no object at {pointer}"));
        node.insert(key.to_string(), value);
    };
    // `f32` limits are widened to `f64` here and shortened again by `tidy_node`.
    for step in ["coarse_step_deg", "min_step_deg"] {
        let pointer = format!("/$defs/CompileConfig/properties/{step}");
        set(&pointer, "minimum", json!(f64::from(MIN_ANGLE_STEP_DEG)));
        set(&pointer, "maximum", json!(f64::from(MAX_ANGLE_STEP_DEG)));
    }
    let matching = "/$defs/MatchConfig/properties";
    set(&format!("{matching}/parallel"), "const", json!(false));
    set(
        &format!("{matching}/parallel"),
        "description",
        json!("Must be false: the WebAssembly build has no threads."),
    );
    set(
        &format!("{matching}/beam_width"),
        "maximum",
        json!(MAX_BEAM_WIDTH),
    );
    set(
        &format!("{matching}/per_angle_topk"),
        "maximum",
        json!(MAX_PER_ANGLE_TOPK),
    );
    set(
        &format!("{matching}/angle_half_range_steps"),
        "maximum",
        json!(MAX_ANGLE_HALF_RANGE_STEPS),
    );
    set("/properties/top_k", "maximum", json!(MAX_TOP_K));
    for step in ["coarse_step_deg", "min_step_deg"] {
        // Superseded by the tighter `minimum` above.
        if let Some(node) = schema
            .pointer_mut(&format!("/$defs/CompileConfig/properties/{step}"))
            .and_then(Value::as_object_mut)
        {
            node.remove("exclusiveMinimum");
        }
    }
}

/// Make the generated schema readable for form UIs, without touching its
/// meaning:
///
/// * Type-level descriptions (root and `$defs`) keep only their first
///   paragraph; the rest of a type's rustdoc is developer-oriented.
/// * Rustdoc intra-doc links are flattened to plain text.
/// * `f32` defaults, which schemars widens to `f64` (`0.3` becomes
///   `0.30000001192092896`), are restored to their shortest `f32` form.
fn tidy_schema(root: &mut Value) {
    if let Some(obj) = root.as_object_mut() {
        first_paragraph(obj);
        if let Some(Value::Object(defs)) = obj.get_mut("$defs") {
            for def in defs.values_mut() {
                if let Some(def) = def.as_object_mut() {
                    first_paragraph(def);
                }
            }
        }
    }
    tidy_node(root);
}

fn first_paragraph(obj: &mut serde_json::Map<String, Value>) {
    if let Some(Value::String(desc)) = obj.get_mut("description") {
        if let Some((head, _)) = desc.split_once("\n\n") {
            *desc = head.to_owned();
        }
    }
}

fn tidy_node(node: &mut Value) {
    match node {
        Value::Object(map) => {
            for (key, child) in map.iter_mut() {
                match child {
                    Value::String(desc) if key == "description" => {
                        *desc = strip_doc_links(desc);
                    }
                    _ => tidy_node(child),
                }
            }
        }
        Value::Array(items) => items.iter_mut().for_each(tidy_node),
        Value::Number(n) => {
            if let Some(f) = n.as_f64().filter(|_| n.is_f64()) {
                let narrow = f as f32;
                // Only numbers that are exactly an `f32` widened to `f64`.
                if f64::from(narrow) == f {
                    let short = format!("{narrow}")
                        .parse::<f64>()
                        .ok()
                        .and_then(serde_json::Number::from_f64);
                    if let Some(short) = short {
                        *node = Value::Number(short);
                    }
                }
            }
        }
        _ => {}
    }
}

/// Flatten rustdoc links: ``[`x`]`` and ``[`x`](path)`` become ``` `x` ```,
/// and reference definitions (`[`x`]: path`) are dropped.
fn strip_doc_links(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for line in text.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("[`") && trimmed.contains("]: ") {
            continue;
        }
        let mut rest = line;
        while let Some(start) = rest.find("[`") {
            let after = &rest[start + 1..];
            let Some(end) = after.find("`]") else { break };
            out.push_str(&rest[..start]);
            out.push_str(&after[..end + 1]);
            rest = &after[end + 2..];
            if let Some(tail) = rest.strip_prefix('(') {
                if let Some(close) = tail.find(')') {
                    rest = &tail[close + 1..];
                }
            }
        }
        out.push_str(rest);
        out.push('\n');
    }
    out.truncate(out.trim_end().len());
    out
}
