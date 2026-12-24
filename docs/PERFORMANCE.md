# Performance

Milliseconds per search with default settings, features `rayon` and `simd`, on one
core unless noted. The images contain noise and structure at all sizes. The template
shows the same scene with other noise, shifted by a fraction of a pixel.

Apple M4 Pro:

| Search | Metric | 32×32 | 64×64 | 128×128 | 256×256 |
|---|---|---|---|---|---|
| Position, 1280×1024 | ZNCC | 5.9 | 2.1 | 1.5 | 2.8 |
| Position, 1280×1024 | SSD | | | 1.4 | |
| Position, 1280×1024, all cores | ZNCC | | | 0.9 | |
| Any rotation, 640×480 | ZNCC | 61 | 18 | 7.5 | |
| Any rotation, 640×480 | SSD | | | 7.2 | |
| Any rotation, 640×480, all cores | ZNCC | | | 2.9 | |
| ±20° and scale 0.8 to 1.2, 640×480 | ZNCC | | | 11 | |

x86-64 (AMD EPYC 9V74, a virtual machine of GitHub Actions):

| Search | Metric | 32×32 | 64×64 | 128×128 | 256×256 |
|---|---|---|---|---|---|
| Position, 1280×1024 | ZNCC | 11 | 4.1 | 3.0 | 5.9 |
| Position, 1280×1024 | SSD | | | 2.9 | |
| Position, 1280×1024, all cores | ZNCC | | | 2.2 | |
| Any rotation, 640×480 | ZNCC | 98 | 27 | 13 | |
| Any rotation, 640×480 | SSD | | | 13 | |
| Any rotation, 640×480, all cores | ZNCC | | | 8.8 | |
| ±20° and scale 0.8 to 1.2, 640×480 | ZNCC | | | 22 | |

Without `simd`, the searches on x86-64 take 1.2 to 1.9 times as long; large templates
gain most from it. Preparing a 128×128 template for any rotation takes 0.6 ms on the
M4 Pro and 1.7 ms on x86-64.

Measured on 24 December 2026. The M4 Pro was running other programs, so its numbers
are the fastest of many samples; those for x86-64 are typical values.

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
