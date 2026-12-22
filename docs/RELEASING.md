# Releasing

A `v*` tag publishes `corrmatch` and `corrmatch-cli` to crates.io, `corrmatch` to
PyPI and `@vitavision/corrmatch` to npm. All three use trusted publishing, so no
tokens are stored.

1. Set the version in the root `Cargo.toml` (twice: the workspace version and the
   `corrmatch` dependency) and in `crates/corrmatch-py/pyproject.toml`.
2. Set the date in `CHANGELOG.md`.
3. If the search changed, update `docs/PERFORMANCE.md` and `docs/VALIDATION.md`,
   and run `python tools/figures.py`.
4. Merge to `main` through a pull request with all checks passing.
5. Tag the merge commit and push the tag:

   ```bash
   git tag vX.Y.Z && git push origin vX.Y.Z
   ```

6. When the three release workflows have finished, create the GitHub release from
   the changelog entry.

No release job uses a GitHub macOS machine, because they can be unavailable for
hours. The macOS wheel is cross-built on Linux, so run the Python tests on a Mac
before tagging. To publish an existing tag to PyPI again:
`gh workflow run release-pypi.yml -f tag=vX.Y.Z`.

A tag with a suffix, such as `v1.2.3-rc.1`, goes to npm under `next`, not `latest`.

Trusted publishing works only for packages that already exist. The first version
of a new package must be published by hand (`cargo publish`, `npm publish`); then
add this repository, the workflow file and its environment (`crates-io`, `pypi` or
`npm`) in the registry's settings.
