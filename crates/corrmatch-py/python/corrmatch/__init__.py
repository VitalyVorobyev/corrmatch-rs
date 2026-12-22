"""Finds a grayscale template in an image, with sub-pixel accuracy.

One-shot matching::

    import corrmatch

    found = corrmatch.match_template(image, template)
    if found is not None:
        print(found.center_x, found.center_y, found.score)

For many images, prepare the template once::

    from corrmatch import CompileConfig, MatchConfig, RotationSearch, Template

    compiled = Template(template).compile(CompileConfig(rotation=RotationSearch()))
    matcher = compiled.matcher(MatchConfig(min_score=0.8, parallel=True))
    for image in images:
        for found in matcher.top_matches(image, k=10):
            print(found)

Images and templates are 2-D numpy arrays of dtype ``uint8``, ``uint16`` or
``float32``, both of the same dtype. The search releases the GIL.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Union

import numpy as np
from numpy.typing import NDArray

from . import _corrmatch
from ._corrmatch import __version__
from .config import (
    AngleRange,
    CompileConfig,
    MatchConfig,
    Region,
    RotationSearch,
    ScaleSearch,
)

#: Supported images.
Image = Union[NDArray[np.uint8], NDArray[np.uint16], NDArray[np.float32]]

__all__ = [
    "AngleRange",
    "CompileConfig",
    "CompiledTemplate",
    "Image",
    "Match",
    "MatchConfig",
    "Matcher",
    "Region",
    "RotationSearch",
    "ScaleSearch",
    "Template",
    "__version__",
    "match_template",
    "rotate_bilinear_masked",
]


@dataclass(frozen=True, slots=True)
class Match:
    """A located template. Pixel centres have integer coordinates.

    Attributes:
        center_x: Column of the template centre.
        center_y: Row of the template centre.
        x: Column of the template's top-left pixel, ignoring rotation and scale.
        y: Row of the template's top-left pixel, ignoring rotation and scale.
        angle_deg: Rotation about the centre in [-180, 180). Positive angles
            turn +x towards +y, clockwise on screen.
        scale: Size of the object relative to the template.
        score: Higher is better; see :class:`MatchConfig`.
    """

    center_x: float
    center_y: float
    x: float
    y: float
    angle_deg: float
    scale: float
    score: float

    def outline(self, template_width: int, template_height: int) -> NDArray[np.float64]:
        """Corners of the template in the image, as a 4x2 array of (x, y).

        These are the outer corners of the top-left, top-right, bottom-right
        and bottom-left pixels.
        """
        half = 0.5 * self.scale * np.array([template_width, template_height])
        corners = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]) * half
        angle = math.radians(self.angle_deg)
        cos, sin = math.cos(angle), math.sin(angle)
        turned = corners @ np.array([[cos, sin], [-sin, cos]])
        outline: NDArray[np.float64] = turned + np.array([self.center_x, self.center_y])
        return outline


class Matcher:
    """Finds a compiled template in images. Safe to share between threads."""

    def __init__(self, template: CompiledTemplate, config: MatchConfig | None = None) -> None:
        self.template = template
        self.config = config or MatchConfig()
        self._native = _corrmatch.Matcher(template._native, self.config.to_json())

    def best_match(self, image: Image) -> Match | None:
        """Returns the best match, or ``None`` if there is none.

        That is the case if nothing reaches ``min_score``, the template does not
        fit into the image or region, or the image is flat.
        """
        found = self.top_matches(image, 1)
        return found[0] if found else None

    def top_matches(self, image: Image, k: int) -> list[Match]:
        """Returns up to ``k`` matches, best first.

        Raises:
            TypeError: If ``image`` is not a 2-D array of the template's dtype.
            ValueError: If the configured region exceeds the image, or a
                ``float32`` image contains NaN or infinity.
        """
        return [Match(*fields) for fields in self._native.top_matches(image, k)]

    def __repr__(self) -> str:
        return f"Matcher({self.template!r}, {self.config!r})"


class CompiledTemplate:
    """A template prepared for matching; see :meth:`Template.compile`."""

    def __init__(self, template: Image, config: CompileConfig | None = None) -> None:
        self.config = config or CompileConfig()
        self._native = _corrmatch.CompiledTemplate(template, self.config.to_json())

    @property
    def width(self) -> int:
        """Template width in pixels."""
        return self._native.width

    @property
    def height(self) -> int:
        """Template height in pixels."""
        return self._native.height

    @property
    def num_levels(self) -> int:
        """Number of pyramid levels in use."""
        return self._native.num_levels

    def matcher(self, config: MatchConfig | None = None) -> Matcher:
        """Creates a matcher. Several can share one compiled template."""
        return Matcher(self, config)

    def __repr__(self) -> str:
        size = f"{self.width}x{self.height}"
        return f"CompiledTemplate({size}, {self._native.dtype}, num_levels={self.num_levels})"


class Template:
    """The pixels to look for: a 2-D array of ``uint8``, ``uint16`` or ``float32``."""

    def __init__(self, pixels: Image) -> None:
        self.pixels: NDArray[Any] = np.array(pixels, order="C")

    @property
    def width(self) -> int:
        """Width in pixels."""
        return int(self.pixels.shape[1])

    @property
    def height(self) -> int:
        """Height in pixels."""
        return int(self.pixels.shape[0])

    def compile(self, config: CompileConfig | None = None) -> CompiledTemplate:
        """Prepares the template for the poses selected by ``config``.

        The default searches over position only.

        Raises:
            TypeError: If the pixels are not a 2-D array of a supported dtype.
            ValueError: If all pixels are equal, or one is not finite.
        """
        return CompiledTemplate(self.pixels, config)


def match_template(
    image: Image,
    template: Image,
    compile_config: CompileConfig | None = None,
    match_config: MatchConfig | None = None,
) -> Match | None:
    """Finds the best match of ``template`` in ``image``, or returns ``None``.

    To search several images, use :class:`Template` and keep the
    :class:`Matcher`; that prepares the template only once.
    """
    return Template(template).compile(compile_config).matcher(match_config).best_match(image)


def rotate_bilinear_masked(
    image: Image, angle_deg: float, fill: float = 0.0
) -> tuple[NDArray[Any], NDArray[np.uint8]]:
    """Rotates an image about its centre, keeping its size.

    Positive angles turn +x towards +y, clockwise on screen.

    Returns:
        The rotated image, and a mask with 1 where the source position lies
        inside ``image``. Other pixels have the value ``fill``.
    """
    return _corrmatch.rotate_bilinear_masked(image, angle_deg, fill)
