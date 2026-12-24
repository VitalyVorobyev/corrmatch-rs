"""The optional visualization module."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg", force=True)

from corrmatch import Match, viz  # noqa: E402

CASE = Path(__file__).resolve().parents[4] / "synthetic_cases" / "rotation_fine_22_5deg"


def test_patch_undoes_the_pose() -> None:
    image = np.arange(400, dtype=np.uint16).reshape(20, 20)
    match = Match(9.5, 7.5, 7.0, 6.0, 90.0, 1.0, 1.0)
    # A template 6 wide and 4 high, turned clockwise, covers 4 columns and 6 rows.
    patch = viz.extract_patch(image, match, 6, 4)
    assert np.allclose(patch, np.rot90(image[5:11, 8:12]))
    outside = Match(0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0)
    assert np.isnan(viz.extract_patch(image, outside, 5, 5)[0, 0])


def test_command_line(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.chdir(CASE)
    target = tmp_path / "figure.png"
    assert viz.main(["--config", "cli_config.json", "--save", str(target)]) == 0
    assert target.stat().st_size > 10_000
    angle = re.search(r"angle_deg=([-.\d]+)", capsys.readouterr().out)
    assert angle is not None and abs(float(angle[1]) - 22.5) < 0.01
