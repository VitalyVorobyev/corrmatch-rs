// Loads the built npm package and checks matching against known truth.
// Run after: wasm-pack build crates/corrmatch-wasm --target web --release
// Usage: node scripts/smoke-npm.mjs [pkg-dir]
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

const pkgDir = resolve(process.argv[2] ?? new URL("../crates/corrmatch-wasm/pkg", import.meta.url).pathname);
const wasm = await import(pathToFileURL(resolve(pkgDir, "corrmatch_wasm.js")).href);
wasm.initSync({ module: readFileSync(resolve(pkgDir, "corrmatch_wasm_bg.wasm")) });

const WIDTH = 240;
const HEIGHT = 200;
const TW = 48;
const TH = 33;
const halfU = (TW - 1) / 2;
const halfV = (TH - 1) / 2;

// One analytic pattern sampled for both the template and the placed copy.
const pattern = (u, v) =>
  Math.max(0, Math.min(255, Math.round(
    128 + 55 * Math.sin(0.21 * u + 0.05 * v) + 40 * Math.cos(0.17 * v - 0.09 * u)
      + 20 * Math.sin(0.11 * (u + 2 * v)) + 0.8 * u,
  )));

const template = new Uint8Array(TW * TH);
for (let j = 0; j < TH; j++) {
  for (let i = 0; i < TW; i++) template[j * TW + i] = pattern(i - halfU, j - halfV);
}

/** Image holding the template rotated clockwise by `angle` about (cx, cy). */
function scene(cx, cy, angle) {
  const sin = Math.sin((angle * Math.PI) / 180);
  const cos = Math.cos((angle * Math.PI) / 180);
  const image = new Uint8Array(WIDTH * HEIGHT);
  for (let y = 0; y < HEIGHT; y++) {
    for (let x = 0; x < WIDTH; x++) {
      const u = cos * (x - cx) + sin * (y - cy);
      const v = -sin * (x - cx) + cos * (y - cy);
      const inside = Math.abs(u) <= halfU + 0.5 && Math.abs(v) <= halfV + 0.5;
      image[y * WIDTH + x] = inside ? pattern(u, v) : 90 + ((x * 7 + y * 3) % 23);
    }
  }
  return image;
}

const defaults = JSON.parse(wasm.default_config_json());
assert.deepEqual(Object.keys(defaults), ["compile", "match", "top_k"]);
assert.equal(defaults.match.min_score, null);
console.log("default config:", JSON.stringify(defaults));

function check(label, raw, cx, cy, angle) {
  const found = JSON.parse(raw).matches[0];
  console.log(label, raw);
  assert.ok(Math.abs(found.center_x - cx) < 0.35, `${label}: center_x ${found.center_x} != ${cx}`);
  assert.ok(Math.abs(found.center_y - cy) < 0.35, `${label}: center_y ${found.center_y} != ${cy}`);
  assert.ok(Math.abs(found.angle_deg - angle) < 1, `${label}: angle ${found.angle_deg} != ${angle}`);
  assert.ok(found.score > 0.99, `${label}: score ${found.score}`);
}

const match = (image, config) =>
  wasm.match_template_json(image, WIDTH, HEIGHT, template, TW, TH, JSON.stringify(config));

// Translation with the untouched default config.
const translated = scene(101.5, 97, 0);
check("translation", match(translated, defaults), 101.5, 97, 0);

// Rotation needs a shallower pyramid than the default for a template this small.
const rotated = { compile: { max_levels: 3 }, match: { max_image_levels: 3, rotation: "enabled" } };
check("rotation", match(scene(130.5, 90, 33), rotated), 130.5, 90, 33);

// Template cut from a region of the image itself. A 30 px high region allows
// only a shallow pyramid.
const shallow = JSON.stringify({ compile: { max_levels: 2 }, match: { max_image_levels: 2 } });
const region = wasm.match_region_json(translated, WIDTH, HEIGHT, 90, 85, 40, 30, shallow);
check("region", region, 90 + 39 / 2, 85 + 29 / 2, 0);

// Errors are catchable JavaScript Errors, and the module stays usable.
for (const [call, expected] of [
  [() => match(translated, { match: { parallel: true } }), /parallel is not supported/],
  [() => match(translated.subarray(1), {}), /expected 48000 bytes/],
  [() => wasm.match_region_json(translated, WIDTH, HEIGHT, -1, 0, 8, 8, "{}"), /non-negative/],
  [() => match(translated, { nope: 1 }), /unknown field/],
]) {
  assert.throws(call, (error) => error instanceof Error && expected.test(error.message));
}
check("after errors", match(translated, defaults), 101.5, 97, 0);

console.log("smoke test passed");
