"""Behaviour of the Python API."""

from __future__ import annotations

import dataclasses
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import corrmatch
from corrmatch import (
    AngleRange,
    CompileConfig,
    MatchConfig,
    Region,
    RotationSearch,
    ScaleSearch,
    Template,
    _corrmatch,
)


def scene(seed: int = 1, size: int = 160) -> np.ndarray:
    """Smooth random texture."""
    noise = np.random.default_rng(seed).normal(size=(size, size))
    for axis in (0, 1):
        for _ in range(3):
            noise = noise + np.roll(noise, 1, axis) + np.roll(noise, 2, axis)
    noise = (noise - noise.min()) / (noise.max() - noise.min())
    return np.round(noise * 255).astype(np.uint8)


IMAGE = scene()
TEMPLATE = IMAGE[50:90, 60:110]


def assert_found(match: corrmatch.Match | None) -> None:
    assert match is not None
    assert (match.x, match.y) == pytest.approx((60, 50), abs=0.05)
    assert (match.center_x, match.center_y) == pytest.approx((84.5, 69.5), abs=0.05)
    assert match.score == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
def test_pixel_types(dtype: type) -> None:
    image = IMAGE.astype(dtype)
    if dtype is not np.uint8:
        image = image * dtype(37)
    assert_found(corrmatch.match_template(image, image[50:90, 60:110]))


@pytest.mark.parametrize(
    "layout",
    [
        np.asfortranarray,
        lambda a: np.pad(a, 7)[7:-7, 7:-7],
        lambda a: np.repeat(np.repeat(a, 2, 0), 3, 1)[::2, ::3],
        lambda a: a[::-1, ::-1].copy()[::-1, ::-1],
    ],
    ids=["fortran", "view", "strided", "reversed"],
)
def test_memory_layouts(layout) -> None:
    image = layout(IMAGE)
    assert np.array_equal(image, IMAGE)
    assert_found(corrmatch.match_template(image, layout(TEMPLATE)))


def test_wrong_arrays() -> None:
    matcher = Template(TEMPLATE).compile().matcher()
    for bad in (IMAGE.astype(np.float64), IMAGE[0], np.stack([IMAGE] * 3, axis=2), [[1, 2]]):
        with pytest.raises(TypeError, match="2-D numpy array"):
            matcher.best_match(bad)
    with pytest.raises(TypeError, match="image is float32 but the template is uint8"):
        matcher.best_match(IMAGE.astype(np.float32))
    with pytest.raises(ValueError, match="zero variance"):
        Template(np.full((20, 20), 7, np.uint8)).compile()
    with pytest.raises(ValueError, match="dimensions"):
        Template(np.zeros((0, 5), np.uint8)).compile()


def test_defaults_agree_with_the_library() -> None:
    compile_json, match_json = _corrmatch.default_configs()

    def rounded(text: str) -> dict:
        # Rust prints 32-bit floats.
        return json.loads(text, parse_float=lambda s: float(np.float32(s)))

    assert rounded(CompileConfig().to_json()) == rounded(compile_json)
    assert rounded(MatchConfig().to_json()) == rounded(match_json)


def test_configs_round_trip() -> None:
    compile_config = CompileConfig(
        max_levels=3,
        rotation=RotationSearch(range=AngleRange(-5, 5), min_step_deg=0.25),
        scale=ScaleSearch(min=0.9),
    )
    match_config = MatchConfig(
        metric="ssd", min_score=-3.0, region=Region(1, 2, 30, 40), angles=AngleRange(-1, 1)
    )
    assert CompileConfig.from_dict(json.loads(compile_config.to_json())) == compile_config
    assert MatchConfig.from_dict(json.loads(match_config.to_json())) == match_config
    assert dataclasses.replace(match_config, metric="zncc").metric == "zncc"


@pytest.mark.parametrize(
    ("config", "values"),
    [
        (MatchConfig, {"beam_width": 0}),
        (MatchConfig, {"beam_width": -1}),
        (MatchConfig, {"metric": "ncc"}),
        (MatchConfig, {"min_score": float("nan")}),
        (MatchConfig, {"angles": AngleRange(5, -5)}),
        (CompileConfig, {"max_levels": 0}),
        (CompileConfig, {"rotation": RotationSearch(min_step_deg=0)}),
        (CompileConfig, {"scale": ScaleSearch(max=3)}),
    ],
)
def test_bad_configs_raise_value_error(config, values) -> None:
    with pytest.raises(ValueError):
        config(**values)


def test_rotation_follows_the_convention() -> None:
    image = scene(2)
    turned, mask = corrmatch.rotate_bilinear_masked(image, 25.0)
    assert (turned.dtype, turned.shape, mask.shape) == (np.uint8, image.shape, image.shape)
    config = CompileConfig(rotation=RotationSearch())
    # The rotation is about the image centre, (79.5, 79.5).
    match = corrmatch.match_template(turned, image[50:110, 40:120], config)
    assert match is not None
    assert (match.center_x, match.center_y) == pytest.approx((79.5, 79.5), abs=0.1)
    assert match.angle_deg == pytest.approx(25.0, abs=0.1)
    # +x turns towards +y.
    outline = match.outline(80, 60)
    assert outline[1][1] > outline[0][1]

    quarter, _ = corrmatch.rotate_bilinear_masked(image, 90.0)
    assert np.array_equal(quarter, np.rot90(image, -1))


def test_nothing_found() -> None:
    matcher = Template(TEMPLATE).compile().matcher(MatchConfig(min_score=0.9))
    assert matcher.best_match(scene(5)) is None
    assert matcher.top_matches(IMAGE[:20, :20], 3) == []


def test_several_matches() -> None:
    image = scene(3)
    image[10:50, 10:60] = TEMPLATE
    image[100:140, 100:150] = TEMPLATE
    matches = Template(TEMPLATE).compile().matcher(MatchConfig(min_score=0.95)).top_matches(image, 5)
    assert sorted((round(m.x), round(m.y)) for m in matches) == [(10, 10), (100, 100)]


def test_region() -> None:
    compiled = Template(TEMPLATE).compile()
    inside = MatchConfig(region=Region(55, 45, 60, 50))
    assert_found(compiled.matcher(inside).best_match(IMAGE))
    outside = MatchConfig(region=Region(150, 0, 60, 50))
    with pytest.raises(ValueError, match="roi out of bounds"):
        compiled.matcher(outside).best_match(IMAGE)


def test_threads_share_a_matcher() -> None:
    matcher = Template(TEMPLATE).compile(CompileConfig(rotation=RotationSearch())).matcher()
    expected = matcher.top_matches(IMAGE, 5)
    with ThreadPoolExecutor(4) as pool:
        for found in pool.map(lambda _: matcher.top_matches(IMAGE, 5), range(8)):
            assert found == expected
    parallel = dataclasses.replace(matcher.config, parallel=True)
    assert matcher.template.matcher(parallel).top_matches(IMAGE, 5) == expected


def test_search_releases_the_gil() -> None:
    image = scene(4, 700)
    config = CompileConfig(max_levels=1, rotation=RotationSearch())
    matcher = Template(image[:40, :40]).compile(config).matcher()
    worker = threading.Thread(target=matcher.best_match, args=(image,))
    worker.start()
    ticks = 0
    while worker.is_alive():
        ticks += 1
    # Holding the GIL would freeze this loop for the whole search.
    assert ticks > 1000
