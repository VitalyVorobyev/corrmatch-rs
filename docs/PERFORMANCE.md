# Performance

## Compared with 0.2.6

Milliseconds per search with default settings, features `rayon` and `simd`. The
images contain noise and structure at all sizes; the template is a crop.

| Search | Metric | Template | 0.2.6 | 0.3.0 | Speed-up |
|---|---|---|---|---|---|
| Position, 1280×1024 | ZNCC | 32×32 | 4.97 | 5.82 | 0.9× |
| Position, 1280×1024 | ZNCC | 64×64 | 2.79 | 1.79 | 1.6× |
| Position, 1280×1024 | ZNCC | 128×128 | 6.09 | 1.17 | 5.2× |
| Position, 1280×1024 | ZNCC | 256×256 | 10.25 | 2.16 | 4.7× |
| Position, 1280×1024 | SSD | 128×128 | 2.76 | 1.10 | 2.5× |
| Position, 1280×1024 | ZNCC, all cores | 128×128 | 3.53 | 0.50 | 7.0× |
| Any rotation, 640×480 | ZNCC | 32×32 | 35.02 | 60.20 | 0.6× |
| Any rotation, 640×480 | ZNCC | 64×64 | 28.55 | 15.10 | 1.9× |
| Any rotation, 640×480 | ZNCC | 128×128 | 84.95 | 6.12 | 13.9× |
| Any rotation, 640×480 | SSD | 128×128 | 34.91 | 6.13 | 5.7× |
| Any rotation, 640×480 | ZNCC, all cores | 128×128 | 18.09 | 1.91 | 9.5× |
| Prepare the template | any rotation | 128×128 | 0.42 | 0.31 | 1.3× |

Apple M4 Pro, 22 December 2026. Both versions ran alternately on the same
scenes, and the table shows the fastest run of each. The machine was busy with
other work, so treat small differences as noise, and the numbers for all cores as
an upper bound. x86-64 has not been measured.

**What is slower, and why.** Around 32 pixels, 0.3.0 halves the template less
often than 0.2.6 and scans a larger image. The deeper pyramid was fast because it
threw away what identifies the template: 0.2.6 missed some of these templates.
Set `region`, a rotation range or `parallel` if this matters to you.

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
