<h1>
  <a href="https://vitavision.dev/"><img src="https://github.com/VitalyVorobyev/corrmatch-rs/raw/main/book/images/vv-favicon-dark.svg" alt="vitavision.dev" height="48" align="left"></a>
  &nbsp;corrmatch
</h1>

[![CI](https://github.com/VitalyVorobyev/corrmatch-rs/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/VitalyVorobyev/corrmatch-rs/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/corrmatch.svg)](https://crates.io/crates/corrmatch)
[![docs.rs](https://img.shields.io/docsrs/corrmatch)](https://docs.rs/corrmatch)
[![PyPI](https://img.shields.io/pypi/v/corrmatch.svg)](https://pypi.org/project/corrmatch/)

Finds a grayscale template in an image: position, and optionally rotation and
scale, to a fraction of a pixel. Written in Rust, with packages for Python and
the browser.

![Five brackets of different rotation and size, each found and outlined](https://github.com/VitalyVorobyev/corrmatch-rs/raw/main/book/images/matches.png)

- **Reproducible.** On one machine, results are identical to the last bit,
  whatever the number of threads and with or without the `simd` feature.
- **Fast on a CPU.** A 128×128 template is found in a 1.3-megapixel image in
  about 1 ms, and at any rotation in a 640×480 image in about 6 ms
  ([details](#speed)).
- **Few moving parts.** No GPU, no OpenCV, no `unsafe` code, and one required
  dependency (`thiserror`).

## Quick start

```toml
[dependencies]
corrmatch = { version = "0.3", features = ["rayon", "simd"] }
```

```rust
use corrmatch::{
    CompileConfig, CorrMatchResult, ImageView, MatchConfig, Matcher, RotationSearch, Template,
};

/// Prints every place where `template` appears in `image`, at any rotation.
fn find(image: ImageView<'_, u8>, template: ImageView<'_, u8>) -> CorrMatchResult<()> {
    // Prepare the template once, then reuse the matcher for every image.
    let poses = CompileConfig::default().with_rotation(RotationSearch::default());
    let compiled = Template::from_view(template)?.compile(&poses)?;
    let matcher = Matcher::new(compiled, MatchConfig::default().with_min_score(0.8))?;

    for found in matcher.top_matches(image, 10)? {
        println!(
            "centre ({:.2}, {:.2}), {:.1}°, score {:.3}",
            found.center_x, found.center_y, found.angle_deg, found.score
        );
    }
    Ok(())
}
```

An `ImageView` borrows any row-major buffer:
`ImageView::from_slice(&pixels, width, height)`, or `ImageView::new` with a
stride. Pixels are `u8`, `u16` or `f32`.

**Python** (`pip install corrmatch`, [guide](https://github.com/VitalyVorobyev/corrmatch-rs/blob/main/crates/corrmatch-py/README.md)):

```python
import corrmatch
from corrmatch import CompileConfig, RotationSearch

found = corrmatch.match_template(image, template, CompileConfig(rotation=RotationSearch()))
```

**JavaScript** (`npm install @vitavision/corrmatch`, [guide](https://github.com/VitalyVorobyev/corrmatch-rs/blob/main/crates/corrmatch-wasm/README.md))
and a **command line tool** (`cargo install corrmatch-cli`,
[guide](https://github.com/VitalyVorobyev/corrmatch-rs/blob/main/crates/corrmatch-cli/README.md))
use the same configuration.

## When to use it

Use it to locate rigid, flat objects whose appearance is known: parts on a
fixture, printed marks, regions of a document or a screen.

Look elsewhere if

- the view changes in perspective, or the object deforms: use feature matching;
- the scale varies by more than a factor of 2 in either direction;
- a large part of the object may be hidden or outside the image. The whole
  template must lie inside the image, and every pixel counts towards the score;
- the template has little structure, or is smaller than about 32 pixels.

## Choosing what to search

`CompileConfig` selects the poses. Each addition multiplies the work, so search
only what can occur:

```rust
use corrmatch::{CompileConfig, RotationSearch, ScaleSearch};

// Position only.
let config = CompileConfig::default();
// Any rotation.
let config = config.with_rotation(RotationSearch::default());
// Up to 10° either way, and 5 % smaller to 5 % larger.
let config = config
    .with_rotation(RotationSearch::between(-10.0, 10.0))
    .with_scale(ScaleSearch::between(0.95, 1.05));
```

`MatchConfig` holds what can change from one search to the next. The fields that
matter most:

| Field | Default | Purpose |
|---|---|---|
| `min_score` | none | Drops weak matches. Without it you always get the best place, even if the object is absent |
| `region` | whole image | Searches a rectangle only |
| `angles` | all compiled | Narrows the rotation range |
| `parallel` | `false` | Uses all cores (feature `rayon`) |
| `metric` | `Zncc` | `Ssd` if brightness and contrast are fixed and should matter |
| `min_distance` | ¼ of the shorter side | Matches closer than this are one object |
| `beam_width` | 8 | Raise it if a clear match is missed; the search takes longer |

**Conventions.** Pixel centres have integer coordinates, x points right and y
down. Positive angles turn clockwise on screen, about the template centre.
ZNCC scores lie in [-1, 1]. SSD scores are the negative mean squared difference,
so 0 is perfect. Higher is always better.

## How it works

![Pipeline: compile, coarse scan, select, refine per level, localize](https://github.com/VitalyVorobyev/corrmatch-rs/raw/main/book/images/pipeline.svg)

Image and template are halved repeatedly. The smallest copies are searched
exhaustively, and the best candidates are followed back to full resolution.
[Design](https://github.com/VitalyVorobyev/corrmatch-rs/blob/main/docs/DESIGN.md) explains
the choices that decide whether this finds the object.

## Accuracy

Default settings on synthetic images with noise, from
[`tests/success_rate.rs`](https://github.com/VitalyVorobyev/corrmatch-rs/blob/main/crates/corrmatch/tests/success_rate.rs).
Templates measure 32×32 to 160×24 pixels.

| Search | Found | Largest error |
|---|---|---|
| Position | 1440 of 1440 | 0.56 px |
| Position and rotation | 128 of 128 | 0.31 px, 0.69° |
| Position, rotation and scale | 40 of 40 | 0.17 px, 0.22°, 0.7 % |

Position errors depend on where the object lies on the pixel grid. Between
pixels the median is 0.09 px, and 95 % are below 0.17 px; on whole pixels the median
is 0.004 px. The largest errors come from the sub-pixel fit, which an uneven
background next to the object can pull to one side.
[Validation](https://github.com/VitalyVorobyev/corrmatch-rs/blob/main/docs/VALIDATION.md)
describes these tests and the file-based cases.

## Speed

One core of an Apple M4 Pro, features `rayon` and `simd`:

| Search | Image | 32×32 | 64×64 | 128×128 | 128×128, all cores |
|---|---|---|---|---|---|
| Position | 1280×1024 | 5.5 ms | 1.7 ms | 1.3 ms | 0.7 ms |
| Position and any rotation | 640×480 | 62 ms | 16 ms | 6.4 ms | 2.3 ms |

Small templates take *longer*, because they cannot be halved as often. See
[performance](https://github.com/VitalyVorobyev/corrmatch-rs/blob/main/docs/PERFORMANCE.md)
for more cases and how to measure them.

## Features

None is enabled by default.

| Feature | Adds |
|---|---|
| `rayon` | `MatchConfig::parallel` |
| `simd` | Code for newer vector extensions, picked at run time. Mainly for x86-64 |
| `image-io` | Loading files through the `image` crate |
| `serde`, `schemars` | Serialization and JSON Schema for configurations and results |
| `tracing` | Spans for each search stage |

The minimum supported Rust version is 1.91.

## More

- [Changelog](https://github.com/VitalyVorobyev/corrmatch-rs/blob/main/CHANGELOG.md),
  with a guide for moving from 0.2 to 0.3
- [Roadmap](https://github.com/VitalyVorobyev/corrmatch-rs/blob/main/ROADMAP.md)
- `corrmatch::lowlevel`: masked scoring and rotation for custom pipelines

Licensed under either [Apache-2.0](https://github.com/VitalyVorobyev/corrmatch-rs/blob/main/LICENSE-APACHE)
or [MIT](https://github.com/VitalyVorobyev/corrmatch-rs/blob/main/LICENSE-MIT), at your option.
