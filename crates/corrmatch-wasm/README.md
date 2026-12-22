# @vitavision/corrmatch

WebAssembly build of [corrmatch](https://github.com/VitalyVorobyev/corrmatch-rs):
template matching on 8-bit grayscale images in the browser, with optional search
over rotation and scale.

```js
import init, {
  default_config_json,
  match_template_json,
  match_region_json,
} from "@vitavision/corrmatch";

await init();

const config = JSON.parse(default_config_json());
config.compile.rotation = {}; // all angles
config.match.min_score = 0.8;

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
      "center_x": 130.5,
      "center_y": 90.0,
      "x": 107.0,
      "y": 74.0,
      "angle_deg": 33.0,
      "scale": 1.0,
      "score": 0.999
    }
  ],
  "template_width": 48,
  "template_height": 33
}
```

`matches` holds up to `top_k` entries, best first. It is empty when nothing
passes `match.min_score`. Without a `min_score` it always holds the
best place, even if the object is absent. `score` is ZNCC (-1 to 1) or, for
`"ssd"`, the negative mean squared difference (0 is perfect).

## Coordinates

- Pixel-centre coordinates: the integer `(i, j)` is the centre of pixel
  `(i, j)`; x points right and y down.
- `center_x`, `center_y`: the template centre. The template turns and scales
  about this point.
- `angle_deg`: **clockwise** on screen, in `[-180, 180)`.
- `scale`: size of the object relative to the template.
- `x`, `y`: where the centre of the template's top-left pixel would be without
  rotation and scale: `center_x - (template_width - 1) / 2`, and the same for y.

To outline a match, take a rectangle of size
`scale * template_width` by `scale * template_height` centred at
`(center_x, center_y)` and rotate it by `angle_deg`. On a canvas, whose integer
coordinates are pixel corners, add 0.5 to the centre.

## Configuration

```js
const config = {
  compile: {
    rotation: { range: { min_deg: -10, max_deg: 10 } }, // omit to keep it upright
    scale: { min: 0.9, max: 1.1 }, // omit for the original size
  },
  match: { min_score: 0.8, region: { x: 0, y: 0, width: 640, height: 240 } },
  top_k: 5,
};
```

Missing fields take their defaults; unknown fields are rejected. The JSON Schema
ships as `@vitavision/corrmatch/schemas/match_request_config.json` and describes
every field.

Limits of this build:

- `match.parallel` must be `false` (no threads).
- `top_k` at most 256, `match.beam_width` at most 1024.
- `compile.rotation.min_step_deg` at least 0.1, `compile.scale.min_step` at
  least 0.001.

The time grows with the number of angles and scales, and templates below about
48 pixels take the longest. Narrow the ranges or set a `region` to stay
interactive.

## License

MIT OR Apache-2.0
