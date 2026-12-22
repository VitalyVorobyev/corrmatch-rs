# Release checklist (crates.io + PyPI + npm)

This is a practical checklist for cutting a tagged release and publishing both:
- the Rust crate `corrmatch` to crates.io
- the Python package `corrmatch` (from `crates/corrmatch-py/`) to PyPI
- the WASM package `@vitavision/corrmatch` (from `crates/corrmatch-wasm/`) to npm

## 1) Prep

- Bump the version in the two places that hold it (all crates inherit the first):
  - `[workspace.package]` in the root `Cargo.toml`
  - `crates/corrmatch-py/pyproject.toml`
- Update `CHANGELOG.md` for the release version/date.
- Run quality gates:

```bash
cargo fmt --all
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features
```

- Re-run validation + benches:
  - Synthetic validation: `docs/VALIDATION.md`
  - Benches: `performance.md`

## 2) crates.io (Rust)

Sanity checks:

```bash
cargo package -p corrmatch --list
```

Publish order:
1. Publish `corrmatch` first.
2. Publish `corrmatch-cli` (it depends on `corrmatch`).

Commands (interactive login):

```bash
cargo publish -p corrmatch
# wait for crates.io index to update
cargo publish -p corrmatch-cli
```

Notes:
- `corrmatch-cli` should specify both `version = "x.y.z"` and `path = ".."` for `corrmatch`
  while developing; Cargo will strip the `path` on publish.
- `cargo package -p corrmatch-cli` will fail until the referenced `corrmatch` version exists on
  crates.io. This is expected; publish `corrmatch` first.

## 3) PyPI (Python)

Local wheel build + tests:

```bash
python -m pip install -U maturin pytest numpy pillow
maturin build --release -m crates/corrmatch-py/Cargo.toml --out dist
python -m pip install dist/*.whl
python -m pytest crates/corrmatch-py/python/tests
```

Publishing (one option):

```bash
maturin publish --release -m crates/corrmatch-py/Cargo.toml
```

Notes:
- A `v*` tag runs `release-pypi.yml`, which builds the Linux, Windows and macOS wheels and uploads them to
  PyPI. The macOS wheel is cross-built on Linux, so no job waits for a GitHub macOS machine. Run the checks
  above on a Mac before tagging.
- To publish an existing tag again: `gh workflow run release-pypi.yml -f tag=vX.Y.Z`.
- Ensure the Python package version matches the Rust crate version.

## 4) npm (WASM)

Local build and checks (the CI `WASM package` job runs the same):

```bash
cargo xtask emit-schemas --check   # without --check to regenerate
cargo test -p corrmatch-wasm
wasm-pack build crates/corrmatch-wasm --target web --release
scripts/bundle-npm-schemas.sh
scripts/check-npm-pack.sh
node scripts/smoke-npm.mjs
```

Pushing a `v*` tag runs `.github/workflows/release-npm.yml`, which publishes
`@vitavision/corrmatch` through npm trusted publishing (no token). The tag must
equal the crate version; a tag with a pre-release suffix (`-rc.1`) is published
under the `next` dist-tag.

One-time setup: trusted publishing can only be configured for an existing
package, so the first version is published by hand with `npm publish`. Then add
the trusted publisher in the package settings on npmjs.com (repository
`VitalyVorobyev/corrmatch-rs`, workflow `release-npm.yml`, environment `npm`)
and create the `npm` environment on GitHub.

## 5) Tag and GitHub release

- Tag `vX.Y.Z` and push the tag.
- Verify CI status (Rust + Python).
- Create/update GitHub Release notes and attach any artifacts you want to distribute.

