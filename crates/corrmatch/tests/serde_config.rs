//! JSON shape of the configuration types (`serde` feature).
#![cfg(feature = "serde")]

use corrmatch::{
    AngleRange, CompileConfig, MatchConfig, Metric, Region, RotationSearch, ScaleSearch,
};
use serde_json::{from_str, to_string};

#[test]
fn configurations_round_trip() {
    for config in [
        CompileConfig::default(),
        CompileConfig::default()
            .with_max_levels(3)
            .with_rotation(RotationSearch::between(-20.0, 35.5))
            .with_scale(ScaleSearch::between(0.9, 1.25)),
    ] {
        let text = to_string(&config).unwrap();
        assert_eq!(from_str::<CompileConfig>(&text).unwrap(), config);
    }
    for config in [
        MatchConfig::default(),
        MatchConfig::default()
            .with_metric(Metric::Ssd)
            .with_min_score(-12.5)
            .with_region(Region::new(1, 2, 30, 40))
            .with_angles(AngleRange::new(-5.0, 5.0)),
    ] {
        let text = to_string(&config).unwrap();
        assert_eq!(from_str::<MatchConfig>(&text).unwrap(), config);
    }
}

#[test]
fn missing_fields_take_their_defaults() {
    assert_eq!(
        from_str::<CompileConfig>("{}").unwrap(),
        CompileConfig::default()
    );
    let config: CompileConfig = from_str(r#"{"rotation": {}, "scale": {"max": 1.5}}"#).unwrap();
    assert_eq!(config.rotation, Some(RotationSearch::default()));
    assert_eq!(config.scale.unwrap().max, 1.5);
    let config: MatchConfig = from_str(r#"{"metric": "ssd", "min_score": null}"#).unwrap();
    assert_eq!(config, MatchConfig::default().with_metric(Metric::Ssd));
}

#[test]
fn unknown_fields_are_rejected() {
    assert!(from_str::<MatchConfig>(r#"{"nms_radius": 6}"#).is_err());
    assert!(from_str::<CompileConfig>(r#"{"rotation": {"step": 1}}"#).is_err());
}
