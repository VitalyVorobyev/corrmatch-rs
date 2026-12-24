# Performance

Milliseconds per search with default settings, features `rayon` and `simd`, on one
core unless noted. The images contain noise and structure at all sizes; the template
is a crop.

| Search | Metric | 32×32 | 64×64 | 128×128 | 256×256 |
|---|---|---|---|---|---|
| Position, 1280×1024 | ZNCC | 5.5 | 1.7 | 1.3 | 2.3 |
| Position, 1280×1024 | SSD | | | 1.1 | |
| Position, 1280×1024, all cores | ZNCC | | | 0.7 | |
| Any rotation, 640×480 | ZNCC | 62 | 16 | 6.4 | |
| Any rotation, 640×480 | SSD | | | 6.4 | |
| Any rotation, 640×480, all cores | ZNCC | | | 2.3 | |
| ±20° and scale 0.8 to 1.2, 640×480 | ZNCC | | | 9.8 | |

Preparing a 128×128 template for any rotation takes 0.39 ms. Measured on an Apple
M4 Pro on 22 December 2026. x86-64 has not been measured.

If a small template takes too long, set `region`, a rotation range or `parallel`.

## What the time depends on

- **The coarsest level.** Its scan usually dominates. The shorter side of the
  template decides how often it can be halved, and each halving saves about a
  factor of 16.
- **The number of poses there.** The full turn has 36 coarse angles; each coarse
  scale multiplies them.
- **`beam_width`** and the number of requested matches, for the finer levels.
- **The pixel type.** `u8` is fastest.

## Measuring

```bash
cargo bench -p corrmatch --features rayon,simd --bench pipeline
```

To compare two states of the code, add `-- --save-baseline before` to the first
run and `-- --baseline before` to the second. For the stages of a single search,
use `corrmatch-cli --config config.json --trace`.

The workflow `bench.yml` compares a version with an earlier one on x86-64:

```bash
gh workflow run bench.yml -f baseline=v0.3.1
```
