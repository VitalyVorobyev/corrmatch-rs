"""Shows matches with matplotlib. Install with ``pip install corrmatch[viz]``."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from . import (
    CompileConfig,
    Image,
    Match,
    MatchConfig,
    Template,
)

__all__ = ["draw_matches", "extract_patch", "load_gray", "show_matches"]

COLORS = ["#00c853", "#00b0ff", "#ffab00", "#ff4081", "#b388ff"]


def load_gray(path: str | Path) -> NDArray[np.uint8]:
    """Loads an image file as 8-bit grayscale."""
    from PIL import Image as PilImage

    with PilImage.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.uint8)


def extract_patch(
    image: Image, match: Match, template_width: int, template_height: int
) -> NDArray[np.float32]:
    """Cuts out a match, turned upright and resized to the template.

    Samples the image bilinearly; positions outside the image are NaN.
    """
    u = (np.arange(template_width) - (template_width - 1) / 2) * match.scale
    v = (np.arange(template_height) - (template_height - 1) / 2) * match.scale
    du, dv = np.meshgrid(u, v)
    angle = math.radians(match.angle_deg)
    x = match.center_x + math.cos(angle) * du - math.sin(angle) * dv
    y = match.center_y + math.sin(angle) * du + math.cos(angle) * dv

    height, width = image.shape
    # Refinement may place the outermost pixels slightly outside.
    inside = (x >= -0.5) & (x <= width - 0.5) & (y >= -0.5) & (y <= height - 0.5)
    x, y = np.clip(x, 0, width - 1), np.clip(y, 0, height - 1)
    x0 = np.minimum(x.astype(int), max(width - 2, 0))
    y0 = np.minimum(y.astype(int), max(height - 2, 0))
    x1, y1 = np.minimum(x0 + 1, width - 1), np.minimum(y0 + 1, height - 1)
    fx, fy = x - x0, y - y0
    pixels = image.astype(np.float64)
    top = pixels[y0, x0] * (1 - fx) + pixels[y0, x1] * fx
    bottom = pixels[y1, x0] * (1 - fx) + pixels[y1, x1] * fx
    patch = np.where(inside, top * (1 - fy) + bottom * fy, np.nan)
    return patch.astype(np.float32)


def draw_matches(
    axes: Any, image: Image, matches: Sequence[Match], template_width: int, template_height: int
) -> None:
    """Draws an image and the outline of each match on matplotlib axes.

    A dot marks the centre and a line points to the middle of the top edge.
    """
    axes.imshow(image, cmap="gray")
    for index, match in reversed(list(enumerate(matches))):
        color = COLORS[index % len(COLORS)]
        corners = match.outline(template_width, template_height)
        closed = np.vstack([corners, corners[:1]])
        top = corners[:2].mean(axis=0)
        axes.plot(closed[:, 0], closed[:, 1], color=color, linewidth=2)
        axes.plot([match.center_x, top[0]], [match.center_y, top[1]], color=color, linewidth=1.5)
        axes.plot(match.center_x, match.center_y, "o", color=color, markersize=4)
        axes.annotate(
            str(index + 1),
            corners[0],
            color="white",
            fontsize=9,
            ha="center",
            va="center",
            bbox={"boxstyle": "circle,pad=0.2", "facecolor": color, "edgecolor": "none"},
        )
    axes.set_xlim(-0.5, image.shape[1] - 0.5)
    axes.set_ylim(image.shape[0] - 0.5, -0.5)
    axes.set_axis_off()


def show_matches(
    image: Image,
    template: Image,
    matches: Sequence[Match],
    *,
    title: str | None = None,
    show: bool = True,
) -> Any:
    """Shows all matches, and the best one next to the template.

    Returns the matplotlib figure. With ``show=False`` it is only created.
    """
    import matplotlib.pyplot as plt

    height, width = template.shape
    figure, axes = plt.subplot_mosaic(
        [["image", "template"], ["image", "patch"], ["image", "difference"]],
        width_ratios=[3, 1],
        figsize=(11, 7),
        layout="constrained",
    )
    draw_matches(axes["image"], image, matches, width, height)
    axes["image"].set_title(title or f"{len(matches)} matches")
    axes["template"].imshow(template, cmap="gray")
    axes["template"].set_title("template")
    if matches:
        best = matches[0]
        patch = extract_patch(image, best, width, height)
        axes["patch"].imshow(patch, cmap="gray")
        axes["patch"].set_title("best match, upright")
        axes["difference"].imshow(np.abs(patch - template.astype(np.float32)), cmap="magma")
        axes["difference"].set_title("absolute difference")
        figure.supxlabel(
            f"best: centre ({best.center_x:.2f}, {best.center_y:.2f}), "
            f"{best.angle_deg:.2f}°, scale {best.scale:.3f}, score {best.score:.4f}",
            fontsize=10,
        )
    for name in ("template", "patch", "difference"):
        axes[name].set_axis_off()
    if show:
        plt.show()
    return figure


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry point, installed as ``corrmatch-viz``."""
    parser = argparse.ArgumentParser(prog="corrmatch-viz", description=__doc__)
    parser.add_argument("--config", type=Path, help="configuration file of corrmatch-cli")
    parser.add_argument("--image", type=Path, help="image to search")
    parser.add_argument("--template", type=Path, help="template to look for")
    parser.add_argument("--rotation", action="store_true", help="search all rotations")
    parser.add_argument("--metric", choices=["zncc", "ssd"])
    parser.add_argument("--top-k", type=int, help="number of matches (default: 1)")
    parser.add_argument("--save", type=Path, help="write the figure to a file instead of showing it")
    args = parser.parse_args(argv)

    config: dict[str, Any] = json.loads(args.config.read_text()) if args.config else {}
    # As in corrmatch-cli, paths are relative to the working directory.
    image_path = args.image or config.get("image_path")
    template_path = args.template or config.get("template_path")
    if not image_path or not template_path:
        parser.error("--image and --template are required without --config")
    compile_values = dict(config.get("compile", {}))
    if args.rotation and compile_values.get("rotation") is None:
        compile_values["rotation"] = {}
    match_values = dict(config.get("match", {}))
    if args.metric:
        match_values["metric"] = args.metric

    image, template = load_gray(image_path), load_gray(template_path)
    matcher = (
        Template(template)
        .compile(CompileConfig.from_dict(compile_values))
        .matcher(MatchConfig.from_dict(match_values))
    )
    top_k = args.top_k if args.top_k is not None else config.get("top_k", 1)
    matches = matcher.top_matches(image, top_k)
    for match in matches:
        print(match)
    figure = show_matches(image, template, matches, show=args.save is None)
    if args.save is not None:
        figure.savefig(args.save, dpi=150)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
