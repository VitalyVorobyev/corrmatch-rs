# corrmatch-cli

Command line tool for [corrmatch](https://github.com/VitalyVorobyev/corrmatch-rs),
driven by a JSON file.

```bash
cargo install corrmatch-cli
corrmatch-cli --print-example > config.json
corrmatch-cli --config config.json
```

```json
{
  "image_path": "image.png",
  "template_path": "template.png",
  "top_k": 3,
  "compile": { "rotation": { "range": { "min_deg": -45, "max_deg": 45 } } },
  "match": { "min_score": 0.7, "parallel": true }
}
```

Only the two paths are required. Relative paths start at the working directory.
The result is printed as JSON, or written to `output_path` if that is set:

```json
{
  "matches": [
    { "center_x": 159.5, "center_y": 119.5, "x": 120.0, "y": 90.0, "angle_deg": 22.5, "scale": 1.0, "score": 0.99 }
  ],
  "template_width": 80,
  "template_height": 60
}
```

`compile` and `match` are the library's `CompileConfig` and `MatchConfig`.
`corrmatch-cli --print-schema` prints the JSON Schema with a description of every
field; unknown fields are rejected. `--trace` logs the time spent in each stage.
