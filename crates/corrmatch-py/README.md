# corrmatch for Python

Finds a grayscale template in an image: position, and optionally rotation and
scale, to a fraction of a pixel. A typed wrapper around the Rust library
[corrmatch](https://github.com/VitalyVorobyev/corrmatch-rs).

```bash
pip install corrmatch          # needs Python 3.10 or newer
pip install "corrmatch[viz]"   # with the matplotlib helpers
```

## Use

Images are 2-D numpy arrays of dtype `uint8`, `uint16` or `float32`. Image and
template must have the same dtype; any memory layout works.

```python
import corrmatch

found = corrmatch.match_template(image, template)
if found is not None:
    print(found.center_x, found.center_y, found.score)
```

To search many images, prepare the template once:

```python
from corrmatch import CompileConfig, MatchConfig, RotationSearch, ScaleSearch, Template

poses = CompileConfig(rotation=RotationSearch(), scale=ScaleSearch(min=0.9, max=1.1))
matcher = Template(template).compile(poses).matcher(MatchConfig(min_score=0.8, parallel=True))

for image in images:
    for found in matcher.top_matches(image, k=10):
        print(found.center_x, found.center_y, found.angle_deg, found.scale, found.score)
```

- Without `min_score` you always get the best place, even if the object is absent.
- Pixel centres have integer coordinates. Positive angles turn clockwise on screen.
- The search releases the GIL, and a matcher can be shared between threads.
- An invalid configuration raises `ValueError` when it is created. An unsupported
  array raises `TypeError`.

`help(corrmatch.MatchConfig)` describes every setting. The
[main README](https://github.com/VitalyVorobyev/corrmatch-rs#readme) explains
when the method fits, how it works, and how accurate and fast it is.

## Show results

```python
from corrmatch import viz

viz.show_matches(image, template, matcher.top_matches(image, k=5))
```

The same from a shell, optionally with a configuration file of `corrmatch-cli`:

```bash
corrmatch-viz --image image.png --template template.png --rotation --top-k 5
corrmatch-viz --config config.json --save figure.png
```

## Build from source

Needs Rust 1.91 or newer.

```bash
cd crates/corrmatch-py
pip install maturin pytest pillow matplotlib
maturin develop --release
pytest python/tests
```
