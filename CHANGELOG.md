# Changelog

## 0.4.1 - 2026-12-24

### Fixed

- Noise in the template no longer pulls the position towards half pixels. On
  photographs of low contrast, the median error of a 64×64 template falls from 0.06
  to 0.013 px. On photographs of machine parts, 95 % of the errors are now below
  0.03 px instead of 0.18 px.
- Matches lie inside the image and `MatchConfig::region` again. In 0.4.0 the
  least-squares fit could move them a few pixels out.

### Added

- `MatchConfig::least_squares`. Set it to `false` to skip the fit if you refine
  matches yourself.

### Changed

- Compiling a 128×128 template takes a third less time, as fast as in 0.3.1. With
  many candidates, only the matches that are returned are fitted.

## 0.4.0 - 2026-12-24

### Changed

- Positions, angles and scales come from a least-squares fit to the pixels. With
  noise, the median position error falls from 0.03 to 0.01 px and the median angle
  error from about 0.1° to 0.01°. Lighting gradients and partly covered objects no
  longer pull the position to one side. Scores keep their meaning. The fit adds up
  to 0.6 ms to a search on an Apple M4 Pro: up to 20 % for position only on one core,
  and up to 10 % with rotation.
- `lowlevel` is covered by the same stability promise as the rest of the API.
  `lowlevel::Peak` is `#[non_exhaustive]`.

### Removed

- `io::view_from_gray_image`, `io::owned_from_gray_image` and
  `io::owned_from_dynamic_image`, so that releases of the `image` crate cannot break
  this API. Use `ImageView::from_slice(img.as_raw(), width, height)` instead, after
  `to_luma8()` for a `DynamicImage`.

## 0.3.1 - 2026-12-22

### Fixed

- `MatchConfig::angles` is a strict limit. Matches could lie outside by almost
  a coarse step (10° by default), and a limit could reach beyond the compiled range.
- `best_match` could return a weaker object than `top_matches`, if the better one
  lay between two steps of the angle or scale grid. Candidates are now ranked after
  their pose has been refined.
- Matches keep `min_distance` after refinement as well.

### Changed

- Position-only searches on one thread are up to 8 % faster for small templates.
- The documentation reports accuracy for objects between pixels, and limits the
  promise of identical results to one machine.

## 0.3.0 - 2026-12-22

Finds more, reports more, and has a smaller API. The configuration changed
incompatibly; see [Moving from 0.2](#moving-from-02).

### Added

- Scale search (`ScaleSearch`), from half to twice the template size.
- Angle ranges (`RotationSearch::range`, narrowed per search by
  `MatchConfig::angles`) and an image region (`MatchConfig::region`).
- `u16` and `f32` pixels, next to `u8`. `io::load_gray16_image` loads files.
- `Match` reports the template centre and the scale. `CompiledTemplate::outline`
  returns the corners.
- Python: `uint16` and `float32` arrays, any memory layout, and the GIL is
  released during the search. The CLI is tested and also available as a library.

### Changed

- The pyramid is filtered with `[1 3 3 1]/8` instead of a 2×2 average, which
  aliased. It stops at a shorter template side of 12 pixels (8 in 0.2.6), or when
  the contrast is gone.
- Scores of `u8` and `u16` images come from exact integer sums. Sequential,
  parallel and vectorized searches return identical bits; before, they differed
  by rounding.
- SSD scores are the negative *mean* squared difference. The sum favoured
  rotations that left fewer template pixels inside the canvas.
- Finding nothing is no longer an error: `best_match` returns `None` and
  `top_matches` an empty list.
- `min_score` applies to the final score only. It used to drop good candidates at
  coarse levels, where scores are lower.
- `min_distance` replaces `nms_radius` and counts pixels of the full image. Six
  pixels used to apply at every level, which is 192 pixels at level 5, and hid
  neighbouring objects.
- The `simd` feature selects code for the CPU at run time, instead of using
  whatever the build targeted.

### Fixed

- Rotated templates are no longer cut off: 100×20 pixels at 90° kept only 20×20.
- Some angle steps, such as 0.3°, skipped neighbouring angles through rounding.
- The angle is refined to `min_step_deg` at any pyramid depth.
- One strong peak could use up all candidates of an angle and hide other objects.
- Python: Fortran-ordered arrays were read transposed, without an error.
- An invalid rotation configuration is rejected when the template is compiled.

### Removed

- The kernel traits, scan functions and rotation banks in `lowlevel`. It now
  offers `MaskedTemplate` and `rotate_bilinear_masked`.
- `tools/viz_detect.py` and `tools/viz_case.sh`; use `corrmatch-viz --config`.

### Moving from 0.2

| 0.2 | 0.3 |
|---|---|
| `CompiledTemplate::compile_unrotated(&t, CompileConfigNoRot::default())` | `t.compile(&CompileConfig::default())` |
| `CompiledTemplate::compile_rotated(&t, CompileConfig::default())` | `t.compile(&CompileConfig::default().with_rotation(RotationSearch::default()))` |
| `MatchConfig::rotation = RotationMode::Enabled` | not needed: the compiled template decides |
| `CompileConfig::{coarse_step_deg, min_step_deg}` | `RotationSearch::{coarse_step_deg, min_step_deg}` |
| `CompileConfig::fill_value` | not needed: nothing is filled |
| `Matcher::new(compiled).with_config(config)` | `Matcher::new(compiled, config)?`, which validates |
| `Matcher::from_arc(arc)` | `Matcher::new(arc, config)?` |
| `matcher.match_image(image)?` | `matcher.best_match(image)?`, an `Option` |
| `matcher.match_image_topk(image, k)?` | `matcher.top_matches(image, k)?` |
| `MatchConfig::min_score = f32::NEG_INFINITY` | `min_score: None` |
| `MatchConfig::min_var_i` | `min_variance` |
| `MatchConfig::nms_radius` | `min_distance`, in pixels of the full image |
| `MatchConfig::{max_image_levels, per_angle_topk, angle_half_range_steps}` | not needed |
| SSD threshold `s` | `s / number of template pixels` |

- **Python:** `match_image` and `match_topk` became `best_match` and
  `top_matches`; `compile_no_rotation()` became `compile()`; `rotation="enabled"`
  became `CompileConfig(rotation=RotationSearch())`.
- **CLI and npm:** `match.rotation: "enabled"` became `compile.rotation: {}`.
  The CLI reads `top_k` and writes `matches`; the first entry is the former
  `best`.
- Results change slightly, so re-check stored scores and thresholds. Templates
  around 32 pixels take longer, larger ones are faster; see
  [performance](docs/PERFORMANCE.md).

## 0.2.6 - 2026-12-22

### Fixed

- Translation-only ZNCC (the default) could not find an exact crop in images of
  about a megapixel or more: the `f32` summed-area tables lost the window
  variance.
- ZNCC scores of large or low-contrast windows could fall far outside `[-1, 1]`
  (0.2 to 2.4 on exact copies) through the same cancellation in the scalar,
  masked, SIMD and rayon kernels. Window sums are now exact integers.
- Small templates returned wrong places with the default depth: a 64x64
  template shrank to 2x2 (4x4 with rotation).

### Changed

- `max_levels` and `max_image_levels` are now upper bounds: the pyramid stops
  where the shorter template side would drop under 8 px. For templates with a
  shorter side under 256 px this changes **results and run time**. Fewer levels
  mean a larger coarsest scan, so rotation search is slower (in WebAssembly on
  1024x1024: 64x64 from 28 to 53 ms, 40x30-class templates from about 20 to
  170 ms, 16x16 from 30 to 430 ms) and the finest
  angle step is coarser (1.25 degrees for 64 px, 5 degrees for 16 to 31 px, with
  the default 10 degree coarse step).

### Added

- `@vitavision/corrmatch`, a WebAssembly package for npm (`corrmatch-wasm`
  crate): `default_config_json`, `match_template_json`, `match_region_json`,
  with a JSON Schema of the request.
- Optional `serde` and `schemars` features on `corrmatch`. A `min_score` of
  `NEG_INFINITY` is written as JSON `null`; unknown config fields are rejected.

## 0.2.2 to 0.2.5 - 2026-08-10

Release workflow fixes; no change to the library. The minimum supported Rust
version is 1.91.

## 0.2.1 - 2026-08-10

Chore release: update dependencies

## 0.2.0 - 2026-04-15

### Breaking Changes

- **Workspace restructure**: library, CLI, and Python bindings moved into
  `crates/corrmatch`, `crates/corrmatch-cli`, and `crates/corrmatch-py` respectively.
  The root `Cargo.toml` is now workspace-only.

- **`#[non_exhaustive]`**: `CorrMatchError`, `Metric`, `RotationMode`,
  `MatchConfig`, `CompileConfig`, and `CompileConfigNoRot` are now marked
  `#[non_exhaustive]`. External callers must use `Default::default()` and
  field mutation (or provided constructors) instead of struct literal syntax.
  Matching on `Metric` and `RotationMode` requires a `_` wildcard arm.

- **Opaque `CompiledTemplate`**: `CompiledTemplate` is now an opaque
  `pub struct` (previously a `pub enum`). The inner types `CompiledTemplateRot`
  and `CompiledTemplateNoRot` are `pub(crate)`. Use `is_rotated()` instead of
  pattern matching on the variants. `CompiledTemplate::compile` (the alias for
  `compile_rotated`) has been removed; use `compile_rotated` directly.

- **`ValidCoord` fields promoted to `u32`**: `ValidCoord { x: u32, y: u32 }`
  (previously `u16`). Code in `lowlevel` that reads `.x` or `.y` from a
  `ValidCoord` value may need type-cast updates.

- **Version bumped to `0.2.0`** across all three crates and `pyproject.toml`.

- **MSRV bumped from 1.70 to 1.88.** The Cargo.lock file is now written in
  v4 format which older toolchains cannot parse, and transitive
  dependencies (notably `moxcms`, pulled in via `image`) require a recent
  cargo/rustc to parse their manifests. 1.88 (June 2025) covers both
  constraints without forcing downstream users onto a bleeding-edge
  toolchain.

### Added

- `CompileConfigNoRot::validate()` method.
- `CompiledTemplate::is_rotated()` public method.
- `Matcher::from_arc(Arc<CompiledTemplate>)` constructor enabling reusable
  matchers from a single compiled template. The Python
  `CompiledTemplate.matcher(cfg)` is now idempotent and can be called
  repeatedly with different configs without recompiling the template.
- MSRV CI job in `.github/workflows/ci.yml`.
- Python-native API layer: `corrmatch.Match`, `corrmatch.MatchConfig`,
  and `corrmatch.CompileConfig` are now `@dataclass(frozen=True, kw_only=True)`
  wrappers with `Literal["zncc", "ssd"]` typing, full Google-style
  docstrings, construction-time validation, and PEP 561 stubs
  (`__init__.pyi`, `_corrmatch.pyi`). Raw PyO3 types remain available under
  `corrmatch._corrmatch`. Type-checked with `mypy --strict` in CI.
- Python test matrix expanded to include 3.10 and 3.12.
- Targeted Criterion benchmark groups for kernel dispatch and
  parallel-vs-sequential.

### Fixed

- `release-pypi.yml` previously referenced a non-existent
  `crates/corrmatch-py/Cargo.toml`; the workspace restructure
  unbreaks the workflow.
- Removed the stale `RUSTSEC-2024-0436` ignore in `audit.yml` — the
  affected crate (`paste`) is no longer in the dependency tree.
- Asymmetric rotation boundary handling between `rotate_u8_bilinear` and
  `rotate_u8_bilinear_masked` is now factored into a shared helper and
  documented.

### Removed

- `TemplatePlan::t_prime()` (alias for `zero_mean()`).
- `CompiledTemplate::compile` (alias for `compile_rotated`).
- Dead `refine_to_finer_level` function in `search/refine.rs`.

## 0.1.0 - 2026-01-31

### Added
- Core matcher API: `Template`, `CompiledTemplate`, `Matcher`, `MatchConfig`.
- Metrics: ZNCC and SSD (SSD scores reported as negative SSE; higher is better).
- Coarse-to-fine pyramid search with optional rotation search on a discrete angle grid.
- Candidate pruning: per-angle Top‑K + 2D NMS + deterministic ordering.
- Refinement across pyramid levels plus final quadratic fits (subpixel/subangle).
- Deterministic parallel execution (feature `rayon`, opt-in via `MatchConfig.parallel`).
- Optional SIMD kernels for unmasked translation-only path (feature `simd`).
- Optional image I/O helpers (feature `image-io`).
- JSON-driven CLI (`corrmatch-cli`) with tracing support.
- Python bindings via PyO3 + maturin (`corrmatch-py`) with numpy-first API.
- Synthetic validation suite (Rust + Python).
- Criterion benchmark suite (`benches/corrmatch.rs`).

### Fixed
- Rotation-enabled matching correctness for large templates by removing `u16` index truncation in
  masked template plans.
