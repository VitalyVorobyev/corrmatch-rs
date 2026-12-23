# Working on corrmatch

corrmatch finds a grayscale template in an image: position, optionally rotation
and scale, scored with ZNCC or SSD, on the CPU. Correct and reproducible results
come first, then speed, then few dependencies. GPU backends, OpenCV and feature
matching are out of scope.

## Checks

Run after every change:

```bash
cargo fmt --all
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features
cargo test -p corrmatch --no-default-features   # the workspace enables most features
cargo xtask emit-schemas --check                # after changing a configuration type
```

Python: `cd crates/corrmatch-py && maturin develop --release && pytest python/tests
&& mypy --strict python/corrmatch`. Benchmarks: see `docs/PERFORMANCE.md`.

## Architecture

### Workspace
- `crates/corrmatch/` - the library
- `crates/corrmatch-cli/` - JSON-driven command line tool
- `crates/corrmatch-py/` - Python package (PyO3, maturin); public API in `python/corrmatch/`
- `crates/corrmatch-wasm/` - npm package `@vitavision/corrmatch`
- `xtask/` - `cargo xtask emit-schemas [--check]` writes the JSON Schemas
- `synthetic_cases/` - ground-truth images, written by `tools/synth_cases/`
- `tools/figures.py` - regenerates the images in `book/images/`
- `tools/photo_accuracy.py` - accuracy on photographs with known shifts

The configuration types in `crates/corrmatch/src/config.rs` are the only
definition: the CLI, Python and npm packages use them through serde. After
changing them, run `cargo xtask emit-schemas` and update
`crates/corrmatch-py/python/corrmatch/config.py`.

### Matching flow
1. `Template::compile(&CompileConfig)` builds a `CompiledTemplate`: one level per
   halving, each with an angle and a scale grid. Poses are rendered on first use.
2. `Matcher::new(compiled, MatchConfig)` validates. `best_match` / `top_matches`:
   exhaustive scan at the coarsest level, local maxima, one candidate per object,
   refinement level by level, then localization of every candidate that can still
   be among the best: smaller pose steps, a parabola, and a least-squares fit.

### Modules in `crates/corrmatch/src/`
- `config.rs`, `bank/` (compiled templates, pose grids), `search/` (matcher)
- `kernel/` - row kernels, window sums, scan for local maxima
- `template/` - template, sampler (rotation and scale), plan (runs of pixels)
- `image/` - views, owned images, pyramid, file loading
- `pixel.rs` - sealed trait for `u8`, `u16`, `f32`
- `lowlevel.rs` - building blocks for custom pipelines

### Feature flags
None is on by default: `rayon`, `simd` (run-time CPU dispatch through
`multiversion`), `image-io`, `serde`, `schemars`, `tracing`.

## Rules

- Rust 2021, stable toolchain. No `unsafe`: the crate forbids it.
- Every public item has rustdoc. Errors are `CorrMatchError`.
- No allocation in hot loops unless justified.
- On one machine, results are bit-identical for any thread count and with or without
  `simd`. Sum integers exactly, and add `f32` pixels in scan order.
- The library works without any feature.
- Compare kernels with a naive reference, use random synthetic images for
  invariants, and add a regression test for every bug.
- `CHANGELOG.md` lists every visible change and is the only place for history.
  `ROADMAP.md` holds open work only. Docs and comments describe the present state.
