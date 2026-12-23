# Validation

Four layers of tests check the results. All run in CI.

**Kernels** (`crates/corrmatch/src/kernel/tests.rs`). Every score is compared with
a direct evaluation of its formula, over random sizes, strides and masks. `u8` and
`u16` scores must be equal to the last bit.

**Success rate** (`crates/corrmatch/tests/success_rate.rs`). Templates are cut
from synthetic scenes of four kinds (white noise, fine texture, natural-looking
structure, parts on a background) and searched in noisy, rotated and scaled
renderings of them, with default settings.

| Search | Found | Limits |
|---|---|---|
| Position | 720 of 720 | 1 px |
| Position and rotation | 128 of 128 | 1 px, 1° |
| Position, rotation and scale | 40 of 40 | 1 px, 1°, 0.02 |

**Accuracy** (`crates/corrmatch/tests/accuracy.rs`). Template and image are
evaluated from the same formula, so the true pose is known exactly. An image that
is shifted by interpolation would not do: this moves fine detail by up to 0.2 px.
Median errors, with noise of 4 grey levels in all cases:

| Condition | Position | Angle | Scale |
|---|---|---|---|
| Noise only | 0.008 to 0.011 px | 0.010° to 0.013° | 0.03 % |
| Gradient of 30 grey levels over the object | 0.010 to 0.014 px | 0.013° to 0.018° | 0.03 % |
| A seventh of the object hidden | 0.011 to 0.015 px | 0.026° to 0.028° | 0.05 % |

The ranges cover searches for position only, with rotation, and with rotation and
scale. With noise only, the largest errors are 0.07 px, 0.30° and 0.27 %. Some
objects with a hidden corner are not found at all. `u8`, `u16` and `f32` images,
ZNCC and SSD are equally accurate.

**File cases** (`crates/corrmatch/tests/synthetic_validation.rs` and
`crates/corrmatch-py/python/tests/test_synthetic.py`). The 15 cases in
`synthetic_cases/` cover blur, noise, lighting, occlusion, borders, similar
objects, and an absent object. Positions must be within 0.25 px and angles within
0.25°; the largest errors are 0.08 px and 0.003°. Scores must reach 0.85, or 0.77
with a quarter of the template hidden. `tools/synth_cases` generates the files.

```bash
cargo test -p corrmatch --all-features --test success_rate -- --nocapture
cargo test -p corrmatch --all-features --test accuracy -- --nocapture
cargo test -p corrmatch --all-features --test synthetic_validation -- --nocapture
```

All scenes are synthetic. They do not show how the matcher copes with real optics,
perspective or changing surfaces.
