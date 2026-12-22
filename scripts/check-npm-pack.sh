#!/usr/bin/env bash
# Assert that the npm tarball built from the wasm-pack output contains what a
# consumer needs. Run after scripts/bundle-npm-schemas.sh.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root/crates/corrmatch-wasm/pkg"

listing="$(npm pack --dry-run --json | node -e '
const out = JSON.parse(require("fs").readFileSync(0, "utf8"));
for (const f of out[0].files) console.log(f.path);
')"
echo "$listing"

for required in schemas/match_request_config.json corrmatch_wasm_bg.wasm corrmatch_wasm.js corrmatch_wasm.d.ts README.md LICENSE-MIT LICENSE-APACHE; do
  if ! grep -qx "$required" <<<"$listing"; then
    echo "error: npm tarball is missing $required" >&2
    exit 1
  fi
done
echo "npm tarball contains the expected files"
