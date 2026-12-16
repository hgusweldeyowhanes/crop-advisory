"""The checked-in study must show that gating cuts bad treatment cards."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_published_numbers():
    summary = json.loads((ROOT / "results" / "summary.json").read_text(encoding="utf-8"))
    primary = summary["primary"]
    assert primary["fptr_gated"] < primary["fptr_baseline"]
    assert primary["ood_rejection_gated"] > primary["ood_rejection_baseline"] + 0.5
    assert primary["field_lab_drop"] > 0.2
    assert primary["under_15mb"]
    assert primary["model_bytes_int8"] < 15 * 1024 * 1024
    assert (ROOT / "data" / "splits" / "hard_field.jsonl").stat().st_size > 0
    assert (ROOT / "web" / "model" / "model.json").stat().st_size < 15 * 1024 * 1024
