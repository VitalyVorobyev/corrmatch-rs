"""Configuration dataclasses.

All of them are immutable, take keyword arguments only, and raise
``ValueError`` on construction if a value is out of range. Use
:func:`dataclasses.replace` to derive a changed copy.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any, Literal

from . import _corrmatch

__all__ = [
    "AngleRange",
    "CompileConfig",
    "MatchConfig",
    "Region",
    "RotationSearch",
    "ScaleSearch",
]


@dataclass(frozen=True)
class AngleRange:
    """Closed interval of angles in degrees.

    It may cross ±180, for example from 170 to 190. A span of 360 or more is a
    full turn.
    """

    min_deg: float
    max_deg: float


@dataclass(frozen=True)
class Region:
    """Rectangle in image pixels."""

    x: int
    y: int
    width: int
    height: int


@dataclass(frozen=True, kw_only=True)
class RotationSearch:
    """Range and resolution of the rotation search.

    Positive angles turn +x towards +y, clockwise on screen.

    Attributes:
        range: Angles to search. The default is the full turn.
        coarse_step_deg: Step at the coarsest pyramid level; halved at each
            finer level.
        min_step_deg: Smallest step. The result is interpolated between steps.
    """

    range: AngleRange = AngleRange(-180.0, 180.0)
    coarse_step_deg: float = 10.0
    min_step_deg: float = 0.5


@dataclass(frozen=True, kw_only=True)
class ScaleSearch:
    """Range and resolution of the scale search.

    A scale of 2 finds objects twice the size of the template.

    Attributes:
        min: Smallest scale, at least 0.5.
        max: Largest scale, at most 2.
        coarse_step: Step at the coarsest pyramid level; halved at each finer
            level.
        min_step: Smallest step. The result is interpolated between steps.
    """

    min: float = 0.8
    max: float = 1.2
    coarse_step: float = 0.1
    min_step: float = 0.01


@dataclass(frozen=True, kw_only=True)
class CompileConfig:
    """How a template is prepared, and which poses are searched.

    Attributes:
        max_levels: Upper bound on pyramid levels. Fewer are used if the
            template would become smaller than 12 pixels or lose its contrast.
        rotation: Rotations to search; ``None`` for upright templates only.
        scale: Scales to search; ``None`` for the original size only.
    """

    max_levels: int = 6
    rotation: RotationSearch | None = None
    scale: ScaleSearch | None = None

    def __post_init__(self) -> None:
        _corrmatch.validate_compile_config(self.to_json())

    def to_json(self) -> str:
        """The configuration in the JSON form used by the command line tool."""
        return json.dumps(asdict(self))

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> CompileConfig:
        """Builds a configuration from parsed JSON; missing fields take defaults."""
        values = dict(values)
        if values.get("rotation") is not None:
            rotation = dict(values["rotation"])
            if "range" in rotation:
                rotation["range"] = AngleRange(**rotation["range"])
            values["rotation"] = RotationSearch(**rotation)
        if values.get("scale") is not None:
            values["scale"] = ScaleSearch(**values["scale"])
        return cls(**values)


@dataclass(frozen=True, kw_only=True)
class MatchConfig:
    """How images are searched.

    Attributes:
        metric: ``"zncc"``, zero-mean normalized cross-correlation in [-1, 1],
            ignores linear brightness and contrast changes. ``"ssd"`` is the
            negative mean squared difference, with 0 for a perfect match.
        parallel: Uses all cores. Results are identical either way.
        min_score: Matches scoring below this are dropped.
        min_variance: Image windows whose grey-level variance is not above this
            value are skipped (ZNCC only).
        min_distance: Matches at most this many pixels apart, along both axes,
            are the same object. ``None`` means a quarter of the shorter
            template side.
        region: Search only this part of the image. Matches lie completely
            inside it.
        angles: Search only these angles, out of those the template was
            compiled for.
        beam_width: Candidates followed from one pyramid level to the next. The
            coarsest level passes on four times as many.
        roi_radius: How far, in pixels of the finer level, to search around a
            candidate.
        least_squares: Fits the position, angle and scale of every returned
            match to the pixels. ``False`` takes less time and is less accurate;
            scores are the same.
    """

    metric: Literal["zncc", "ssd"] = "zncc"
    parallel: bool = False
    min_score: float | None = None
    min_variance: float = 1e-8
    min_distance: int | None = None
    region: Region | None = None
    angles: AngleRange | None = None
    beam_width: int = 8
    roi_radius: int = 4
    least_squares: bool = True

    def __post_init__(self) -> None:
        _corrmatch.validate_match_config(self.to_json())

    def to_json(self) -> str:
        """The configuration in the JSON form used by the command line tool."""
        return json.dumps(asdict(self))

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> MatchConfig:
        """Builds a configuration from parsed JSON; missing fields take defaults."""
        values = dict(values)
        if values.get("region") is not None:
            values["region"] = Region(**values["region"])
        if values.get("angles") is not None:
            values["angles"] = AngleRange(**values["angles"])
        return cls(**values)
