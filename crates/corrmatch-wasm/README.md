# @vitavision/corrmatch

WebAssembly build of [corrmatch](https://github.com/VitalyVorobyev/corrmatch-rs):
coarse-to-fine template matching (ZNCC or SSD, optional rotation search) on
8-bit grayscale images, in the browser.

```js
import init, {
  default_config_json,
  match_template_json,
  match_region_json,
} from "@vitavision/corrmatch";

await init();

const config = JSON.parse(default_config_json());
config.match.rotation = "enabled";
config.compile.max_levels = 3;
config.match.max_image_levels = 3;

// image and template: Uint8Array, row-major, one byte per pixel
const result = JSON.parse(
  match_template_json(image, width, height, template, tw, th, JSON.stringify(config)),
);

// or cut the template from the image: x, y, width, height in whole pixels
const same = JSON.parse(
  match_region_json(image, width, height, x, y, w, h, JSON.stringify(config)),
);
```

Images are grayscale; convert RGBA canvas data before calling. All errors are
thrown as `Error` with a message. The calls are synchronous, so run them in a
Web Worker.

## Result

```json
{
  "matches": [
    {
      "x": 107.01,
      "y": 73.98,
      "center_x": 130.51,
      "center_y": 89.98,
      "angle_deg": 33.06,
      "score": 0.9998
    }
  ],
  "template_width": 48,
  "template_height": 33
}
```

`matches` holds up to `top_k` entries, best first. It is empty when nothing
passes `match.min_score`. `score` is ZNCC (about -1 to 1) or, for `"ssd"`, the
negative sum of squared differences.

## Coordinates

- Pixel-centre coordinates: the integer `(i, j)` is the centre of pixel
  `(i, j)`; x points right and y down.
- `x`, `y`: position of the centre of the template's top-left pixel when the
  unrotated template is placed on the match, with sub-pixel refinement.
- `center_x = x + (template_width - 1) / 2`, and the same for y. The template
  turns about this point, so it is the one to draw from.
- `angle_deg`: rotation about the centre, **clockwise** on screen, in
  `[-180, 180)`. It is `0` when rotation is disabled.

To outline a match, take the rectangle of size
`template_width x template_height` centred at `(center_x, center_y)` and rotate
it by `angle_deg`. On a canvas, whose integer coordinates are pixel corners,
add 0.5 to the centre.

Sub-pixel positions come from a parabolic fit and can be off by a few tenths of
a pixel. Angles can be off by one step of the finest angle grid.

## Configuration

The JSON Schema ships as `@vitavision/corrmatch/schemas/match_request_config.json`.
Missing fields take their defaults; unknown fields are rejected.

**Set the pyramid depth for small templates.** `compile.max_levels` and
`match.max_image_levels` default to the library's 6, which shrinks a template by
32x at the coarsest level. For templates under about 250 px that level is too
small to be distinctive and the search can return a wrong place. Keep the
shorter template side at 8 px or more on the coarsest level:

```js
const levels = Math.max(1, Math.min(6, Math.floor(Math.log2(Math.min(tw, th) / 8)) + 1));
config.compile.max_levels = levels;
config.match.max_image_levels = levels;
```

The content of the template matters too: fine noise-like texture does not
survive downsampling and needs fewer levels.

Limits of this build:

- `match.parallel` must be `false` (no threads).
- `top_k` at most 256, `match.beam_width` at most 1024, `match.per_angle_topk`
  at most 4096, `match.angle_half_range_steps` at most 64.
- Angle steps of at least 0.1 degrees.
- A rotation search whose exhaustively scanned level would hold more than 2^24
  template pixels over all angles is rejected (large template with a very
  shallow pyramid).
- With rotation enabled the template is rotated inside its own `w x h` canvas,
  so elongated templates keep only their central part at large angles.

## License

MIT OR Apache-2.0
