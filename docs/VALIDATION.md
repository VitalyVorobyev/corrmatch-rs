# Validation

Three layers of tests check the results. All run in CI.

**Kernels** (`crates/corrmatch/src/kernel/tests.rs`). Every score is compared with
a direct evaluation of its formula, over random sizes, strides and masks. `u8` and
`u16` scores must be equal to the last bit.

**Success rate** (`crates/corrmatch/tests/success_rate.rs`). Templates are cut
from, or rendered into, synthetic scenes of four kinds (white noise, fine texture,
natural-looking structure, parts on a background) with added noise, and searched
with default settings.

| Search | Found | Limits | Median error | Largest error |
|---|---|---|---|---|
| Position, on whole pixels | 720 of 720 | 1 px | 0.004 px | 0.33 px |
| Position, between pixels | 720 of 720 | 1 px | 0.09 px | 0.56 px |
| Position and rotation | 128 of 128 | 1 px, 1° | | 0.31 px, 0.69° |
| Position, rotation and scale | 40 of 40 | 1 px, 1°, 0.02 | | 0.17 px, 0.22°, 0.0072 |

Between pixels, 95 % of the errors are below 0.17 px.

**File cases** (`crates/corrmatch/tests/synthetic_validation.rs` and
`crates/corrmatch-py/python/tests/test_synthetic.py`). The 15 cases in
`synthetic_cases/` cover blur, noise, lighting, occlusion, borders, similar
objects, and an absent object. Positions must be within 0.25 px and angles within
0.25°; the largest errors are 0.12 px and 0.11°. Scores must reach 0.85, or 0.77
with a quarter of the template hidden. `tools/synth_cases` generates the files.

```bash
cargo test -p corrmatch --all-features --test success_rate -- --nocapture
cargo test -p corrmatch --all-features --test synthetic_validation -- --nocapture
```

All scenes are synthetic. They do not show how the matcher copes with real optics,
perspective or changing surfaces.
