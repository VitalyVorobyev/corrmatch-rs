//! JSON round trips of the config types (`serde` feature).
#![cfg(feature = "serde")]

use corrmatch::{CompileConfig, MatchConfig, Metric, RotationMode};

#[test]
fn default_match_config_round_trips_through_null_min_score() {
    let text = serde_json::to_string(&MatchConfig::default()).unwrap();
    assert!(text.contains(r#""min_score":null"#), "{text}");

    let parsed: MatchConfig = serde_json::from_str(&text).unwrap();
    assert_eq!(parsed.min_score, f32::NEG_INFINITY);
    assert_eq!(serde_json::to_string(&parsed).unwrap(), text);
}

#[test]
fn finite_values_and_enum_names_round_trip() {
    let parsed: MatchConfig =
        serde_json::from_str(r#"{"metric":"ssd","rotation":"enabled","min_score":-12.5}"#).unwrap();
    assert_eq!(parsed.metric, Metric::Ssd);
    assert_eq!(parsed.rotation, RotationMode::Enabled);
    assert_eq!(parsed.min_score, -12.5);
    assert_eq!(parsed.beam_width, MatchConfig::default().beam_width);

    let compile: CompileConfig = serde_json::from_str("{}").unwrap();
    assert_eq!(compile.max_levels, CompileConfig::default().max_levels);
    assert!(serde_json::from_str::<CompileConfig>(r#"{"nope":1}"#).is_err());
}
