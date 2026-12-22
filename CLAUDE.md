# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

CorrMatch is a CPU-first template matching library for grayscale images in Rust. It implements coarse-to-fine pyramid search with optional rotation and scale and two metrics: ZNCC (Zero-Mean Normalized Cross-Correlation) and SSD (Sum of Squared Differences). The focus is deterministic, reproducible matching for industrial inspection and document alignment.

## Build Commands

```bash
# Quality gates (run after modifications)
cargo fmt --all
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features

# Build library and CLI
cargo build
cargo build -p corrmatch-cli

# Run CLI
cargo run -p corrmatch-cli -- --config config.json
cargo run -p corrmatch-cli -- --print-schema
cargo run -p corrmatch-cli -- --print-example

# Run specific test
cargo test test_name
cargo test --features rayon  # with parallelism

# Benchmarks
cargo bench

# Documentation
cargo doc --no-deps --workspace
```

## Architecture

### Workspace structure
- `crates/corrmatch/` - the library
- `crates/corrmatch-cli/` - JSON-driven command line tool
- `crates/corrmatch-py/` - Python package (PyO3, maturin); public API in `python/corrmatch/`
- `crates/corrmatch-wasm/` - npm package `@vitavision/corrmatch`
- `xtask/` - `cargo xtask emit-schemas [--check]` writes the JSON Schemas
- `synthetic_cases/` - ground-truth images, written by `tools/synth_cases/`
- `tools/figures.py` - regenerates the images in `book/images/`

The configuration types in `crates/corrmatch/src/config.rs` are the only
definition: the CLI, Python and npm packages use them through serde. After
changing them, run `cargo xtask emit-schemas` and update
`crates/corrmatch-py/python/corrmatch/config.py`.

### Matching flow
1. `Template::compile(&CompileConfig)` builds a `CompiledTemplate`: one level per
   halving, each with an angle and a scale grid. Poses are rendered on first use.
2. `Matcher::new(compiled, MatchConfig)` validates. `best_match` / `top_matches`:
   exhaustive scan at the coarsest level, local maxima, one candidate per object,
   refinement level by level, then sub-pixel and sub-step localization.

### Modules in `crates/corrmatch/src/`
- `config.rs`, `bank/` (compiled templates, pose grids), `search/` (matcher)
- `kernel/` - row kernels, window sums, scan for local maxima
- `template/` - template, sampler (rotation and scale), plan (runs of pixels)
- `image/` - views, owned images, pyramid, file loading
- `pixel.rs` - sealed trait for `u8`, `u16`, `f32`
- `lowlevel.rs` - building blocks for custom pipelines

### Feature flags
None is on by default: `rayon`, `simd` (run-time CPU dispatch through
`multiversion`), `image-io`, `serde`, `schemars`, `tracing`. The workspace
dependency turns most of them on, so test the library alone with
`cargo test -p corrmatch --no-default-features`.

## Coding Standards

- Rust 2021 edition, stable toolchain
- Every public item must have rustdoc
- Use `Result<T, CorrMatchError>` with `thiserror`
- No allocations in hot loops unless justified
- No `unsafe`: the crate forbids it
- Results must be bit-identical for any thread count and instruction set. Sum integers exactly, and add `f32` pixels in scan order
