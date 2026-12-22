//! The effective pyramid depth: `max_levels` is an upper bound, and the shorter
//! template side stays at least 8 px on the coarsest level.

use corrmatch::{CompileConfig, CompileConfigNoRot, CompiledTemplate, Template};

fn depth(width: usize, height: usize, max_levels: usize) -> [usize; 2] {
    let data = (0..width * height).map(|i| (i * 89 % 251) as u8).collect();
    let template = Template::new(data, width, height).unwrap();

    let mut unrotated = CompileConfigNoRot::default();
    unrotated.max_levels = max_levels;
    let mut rotated = CompileConfig::default();
    rotated.max_levels = max_levels;
    rotated.precompute_coarsest = false;

    [
        CompiledTemplate::compile_unrotated(&template, unrotated)
            .unwrap()
            .num_levels(),
        CompiledTemplate::compile_rotated(&template, rotated)
            .unwrap()
            .num_levels(),
    ]
}

#[test]
fn coarsest_level_keeps_the_shorter_side_at_eight_pixels() {
    for (width, height, expected) in [
        (7, 7, 1),
        (15, 64, 1),
        (16, 16, 2),
        (40, 30, 2),
        (64, 64, 4),
        (128, 128, 5),
        (255, 255, 5),
        // From here on the default of 6 levels is reached, as before.
        (256, 256, 6),
        (512, 300, 6),
    ] {
        assert_eq!(depth(width, height, 6), [expected; 2], "{width}x{height}");
    }
}

#[test]
fn max_levels_stays_an_upper_bound() {
    assert_eq!(depth(256, 256, 3), [3, 3]);
    assert_eq!(depth(64, 64, 1), [1, 1]);
}
