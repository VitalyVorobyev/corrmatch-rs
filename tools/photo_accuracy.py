#!/usr/bin/env python3
"""Measures position and angle errors on photographs, with exactly known shifts.

    pip install ./crates/corrmatch-py numpy pillow scipy
    python tools/photo_accuracy.py FOLDER_WITH_PHOTOGRAPHS

A photograph is reduced by averaging 4x4 pixels into one. Starting the blocks `i`
pixels further right moves the scene by exactly `i / 4` pixels to the left, so
two reductions show the same real scene with a known shift. Templates are cut
from one reduction and searched in seven others, position only and with any
rotation up to 10 degrees; the true angle is 0. Use photographs of at least
2000 pixels that are sharp and not strongly compressed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from corrmatch import AngleRange, CompileConfig, RotationSearch, Template

REDUCTION = 4
LENS_BLUR = 0.6  # reduced pixels
NOISE = 1.0  # grey levels
OFFSETS = [(1, 0), (0, 1), (2, 2), (3, 1), (1, 3), (2, 3), (3, 2)]
SIDES = (32, 64)
TEMPLATES = 8  # per photograph and size
MARGIN = 40  # searched around the template
MIN_CONTRAST = 8.0  # standard deviation in grey levels
GROSS = 0.5  # pixels


def reduce(photo: np.ndarray, i: int, j: int, rng: np.random.Generator) -> np.ndarray:
    n = REDUCTION
    height, width = ((size - n + 1) // n for size in photo.shape)
    blocks = photo[j : j + n * height, i : i + n * width].reshape(height, n, width, n)
    image = blocks.mean(axis=(1, 3)) + rng.normal(0.0, NOISE, (height, width))
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def measure(path: Path, channel: str) -> list[tuple[int, bool, float, float]]:
    """(template side, rotation searched, position error, angle error) per search."""
    image = Image.open(path).convert("RGB")
    band = image.convert("L") if channel == "luma" else image.getchannel(channel[0].upper())
    photo = np.asarray(band, np.float32)[:4000, :4000]
    photo = gaussian_filter(photo, LENS_BLUR * REDUCTION, mode="nearest")
    rng = np.random.default_rng(1)
    reference = reduce(photo, 0, 0, rng)
    scenes = {offset: reduce(photo, *offset, rng) for offset in OFFSETS}
    height, width = reference.shape
    errors = []
    for side in SIDES:
        found = 0
        for _ in range(400):
            x = int(rng.integers(MARGIN, width - side - MARGIN))
            y = int(rng.integers(MARGIN, height - side - MARGIN))
            template = reference[y : y + side, x : x + side]
            if template.std() < MIN_CONTRAST:
                continue
            for rotation in (None, RotationSearch(range=AngleRange(-10.0, 10.0))):
                matcher = Template(template).compile(CompileConfig(rotation=rotation)).matcher()
                for (i, j), scene in scenes.items():
                    window = scene[
                        y - MARGIN : y + side + MARGIN, x - MARGIN : x + side + MARGIN
                    ]
                    match = matcher.best_match(window)
                    assert match is not None
                    dx = match.x - MARGIN + i / REDUCTION
                    dy = match.y - MARGIN + j / REDUCTION
                    error = max(abs(dx), abs(dy))
                    errors.append((side, rotation is not None, error, abs(match.angle_deg)))
            found += 1
            if found == TEMPLATES:
                break
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--channel", choices=["luma", "red", "green", "blue"], default="luma")
    args = parser.parse_args()
    paths = sorted(p for p in args.folder.iterdir() if p.suffix.lower() in {".jpg", ".png", ".tif"})
    if not paths:
        parser.error(f"no photographs in {args.folder}")
    rows = [row for path in paths for row in measure(path, args.channel)]
    print(f"{len(paths)} photographs. Medians and 95 % limits without the errors above {GROSS} px")
    print("| Template | Search | Position | 95 % below | Angle | Above 0.5 px |")
    print("|---|---|---|---|---|---|")
    for side in SIDES:
        for rotated in (False, True):
            data = np.array([row[2:] for row in rows if row[:2] == (side, rotated)])
            if not len(data):
                continue
            good = data[data[:, 0] <= GROSS]
            angle = f"{np.median(good[:, 1]):.3f}°" if rotated else ""
            print(
                f"| {side}×{side} | {'with rotation' if rotated else 'position'} "
                f"| {np.median(good[:, 0]):.3f} px | {np.percentile(good[:, 0], 95):.2f} px "
                f"| {angle} | {100 * (1 - len(good) / len(data)):.1f} % |"
            )


if __name__ == "__main__":
    main()
