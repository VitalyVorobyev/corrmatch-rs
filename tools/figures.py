#!/usr/bin/env python3
"""Regenerates the README figures in book/images.

Needs the Python package with its viz extra:
    pip install "./crates/corrmatch-py[viz]"
    python tools/figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from corrmatch import CompileConfig, MatchConfig, RotationSearch, ScaleSearch, Template
from corrmatch.viz import draw_matches

OUT = Path(__file__).resolve().parents[1] / "book" / "images"
SUPERSAMPLE = 4


def part(width: int, height: int) -> Image.Image:
    """A machined bracket, drawn large, with transparency around it."""
    s = SUPERSAMPLE
    image = Image.new("LA", (width * s, height * s), (0, 0))
    draw = ImageDraw.Draw(image)

    def box(x0: float, y0: float, x1: float, y1: float) -> list[float]:
        return [x0 * s, y0 * s, x1 * s, y1 * s]

    draw.rounded_rectangle(box(2, 2, width - 3, 36), 8 * s, fill=(196, 255))
    draw.rounded_rectangle(box(2, 2, 36, height - 3), 8 * s, fill=(196, 255))
    draw.rounded_rectangle(box(44, 12, width - 28, 26), 7 * s, fill=(70, 255))
    for x, y, r in [(19, 19, 9), (19, height - 18, 7), (width - 15, 19, 6)]:
        draw.ellipse(box(x - r, y - r, x + r, y + r), fill=(60, 255))
    return image


def parts_scene(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """An image with five brackets, and the template."""
    width, height, s = 640, 400, SUPERSAMPLE
    y, x = np.mgrid[0:height, 0:width]
    background = Image.fromarray((105 + 22 * x / width + 12 * y / height).astype(np.uint8))
    scene = background.resize((width * s, height * s), Image.Resampling.BILINEAR)
    size = (110, 84)
    placements = [
        ((112, 100), 0, 1.0),
        ((305, 95), 62, 0.9),
        ((520, 110), -140, 1.15),
        ((190, 285), 118, 1.1),
        ((440, 290), -27, 1.0),
    ]
    for (cx, cy), angle, scale in placements:
        big = part(*size)
        big = big.resize((round(big.width * scale), round(big.height * scale)))
        # Pillow turns counter-clockwise.
        big = big.rotate(-angle, resample=Image.Resampling.BICUBIC, expand=True)
        corner = (round(cx * s - big.width / 2), round(cy * s - big.height / 2))
        scene.paste(big.getchannel("L"), corner, big.getchannel("A"))
    scene = scene.resize((width, height), Image.Resampling.BOX)
    scene = scene.filter(ImageFilter.GaussianBlur(0.6))
    pixels = np.asarray(scene, dtype=np.float64) + rng.normal(0, 5, (height, width))
    image = np.clip(np.round(pixels), 0, 255).astype(np.uint8)
    (cx, cy), (w, h) = placements[0][0], size
    template = image[cy - h // 2 - 4 : cy + h // 2 + 4, cx - w // 2 - 4 : cx + w // 2 + 4]
    return image, template


def matches_figure() -> None:
    image, template = parts_scene(np.random.default_rng(3))
    config = CompileConfig(rotation=RotationSearch(), scale=ScaleSearch())
    matcher = Template(template).compile(config).matcher(MatchConfig(min_score=0.7))
    matches = matcher.top_matches(image, 10)
    assert len(matches) == 5, matches
    figure, axes = plt.subplot_mosaic(
        [["template", "image"], ["text", "image"]],
        width_ratios=[1, 3.2],
        figsize=(10, 4.6),
        layout="constrained",
    )
    height, width = template.shape
    draw_matches(axes["image"], image, matches, width, height)
    axes["image"].set_title(f"{len(matches)} matches")
    axes["template"].imshow(template, cmap="gray", vmin=0, vmax=255)
    axes["template"].set_title("Template")
    axes["template"].set_axis_off()
    rows = [" #    angle  scale  score"]
    rows += [
        f"{i:2} {m.angle_deg:7.1f}°  {m.scale:.2f}   {m.score:.2f}"
        for i, m in enumerate(matches, start=1)
    ]
    axes["text"].text(0, 1, "\n".join(rows), family="monospace", fontsize=8.5, va="top")
    axes["text"].set_axis_off()
    figure.savefig(OUT / "matches.png", dpi=110)
    plt.close(figure)


def halve(image: np.ndarray, taps: list[float]) -> np.ndarray:
    """Filters with `taps` along both axes and keeps every second sample."""
    kernel = np.array(taps) / sum(taps)
    pad = len(taps) // 2 - 1
    for _ in range(2):
        padded = np.pad(image, ((0, 0), (pad, pad)), mode="edge")
        size = image.shape[1] // 2
        image = sum(k * padded[:, i : i + 2 * size : 2] for i, k in enumerate(kernel)).T
    return image


def zncc(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def knurled_disc(size: int) -> np.ndarray:
    """A round part with a fine diamond pattern, on a plain background."""
    s = SUPERSAMPLE
    y, x = (np.mgrid[0 : size * s, 0 : size * s] + 0.5) / s
    radius = np.hypot(x - 0.47 * size, y - 0.52 * size)
    knurl = np.sin(1.33 * x + 0.62 * y) + np.sin(1.33 * x - 0.62 * y)
    pixels = np.where(radius < 0.36 * size, 135 + 45 * knurl, 75)
    pixels = np.where(radius < 0.13 * size, 205, pixels)
    return pixels.reshape(size, s, size, s).mean(axis=(1, 3))


def pyramid_figure() -> None:
    """The same patch, cut out before and after downsampling."""
    levels, side = 2, 112
    scene = knurled_disc(160)
    # Not a multiple of the downsampling factor: the usual case.
    x, y = 18, 26
    figure, axes = plt.subplot_mosaic(
        [["full", "t0", "i0", "d0"], ["full", "t1", "i1", "d1"]],
        width_ratios=[1.9, 1, 1, 1],
        figsize=(10, 4.5),
        layout="constrained",
    )
    shown = {"cmap": "gray", "vmin": 30, "vmax": 225}
    axes["full"].imshow(scene[y : y + side, x : x + side], **shown)
    axes["full"].set_title("Template, full resolution")
    for row, (name, taps) in enumerate([("2×2 average", [1, 1]), ("[1 3 3 1]/8", [1, 3, 3, 1])]):
        image, template = scene, scene[y : y + side, x : x + side]
        for _ in range(levels):
            image, template = halve(image, taps), halve(template, taps)
        small = side >> levels
        patches = [
            image[dy : dy + small, dx : dx + small]
            for dx in range(x >> levels, (x >> levels) + 2)
            for dy in range(y >> levels, (y >> levels) + 2)
        ]
        patch = max(patches, key=lambda patch: zncc(patch, template))
        axes[f"t{row}"].imshow(template, **shown)
        axes[f"t{row}"].set_title(f"{name}: template", fontsize=10)
        axes[f"i{row}"].imshow(patch, **shown)
        axes[f"i{row}"].set_title("same place in the image", fontsize=10)
        axes[f"d{row}"].imshow(patch - template, cmap="gray", vmin=-97, vmax=97)
        axes[f"d{row}"].set_title(f"difference, ZNCC {zncc(patch, template):.2f}", fontsize=10)
    for axis in axes.values():
        axis.set_axis_off()
    figure.savefig(OUT / "pyramid.png", dpi=110)
    plt.close(figure)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    matches_figure()
    pyramid_figure()
