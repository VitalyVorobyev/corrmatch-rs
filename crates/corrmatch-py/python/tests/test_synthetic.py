"""Ground-truth cases written by ``tools/synth_cases/generate_cases.py``."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from corrmatch import CompileConfig, Template
from corrmatch.viz import load_gray

ROOT = Path(__file__).resolve().parents[4] / "synthetic_cases"
CASES = [case["case_id"] for case in json.loads((ROOT / "manifest.json").read_text())["cases"]]


@pytest.mark.parametrize("case_id", CASES)
def test_case(case_id: str) -> None:
    folder = ROOT / case_id
    config = json.loads((folder / "cli_config.json").read_text())
    truth = json.loads((folder / "meta.json").read_text())["instances"]
    compiled = Template(load_gray(folder / "template.png")).compile(
        CompileConfig.from_dict(config["compile"])
    )
    found = compiled.matcher().top_matches(load_gray(folder / "image.png"), config["top_k"])

    if not truth:
        assert found[0].score < 0.5
    for instance in truth:
        nearest = min(found, key=lambda m: abs(m.x - instance["x"]) + abs(m.y - instance["y"]))
        assert (nearest.x, nearest.y) == pytest.approx((instance["x"], instance["y"]), abs=0.25)
        assert nearest.angle_deg == pytest.approx(instance["angle_deg"], abs=0.25)
        assert nearest.score > 0.75
