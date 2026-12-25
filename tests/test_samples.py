"""The sample chips the phone shows must keep their expected decisions."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from cropadv.leafnet import score_rgb

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "web" / "model" / "model.json"
SAMPLES = ROOT / "web" / "samples"

EXPECTED = {
    "real_healthy.png": ("advise", "healthy"),
    "real_rust.png": ("advise", "leaf_rust"),
    "real_miner.png": ("advise", "leaf_miner"),
    "real_eye.png": ("advise", "brown_eye_spot"),
    "real_phoma.png": ("advise", "phoma"),
}


def _frame(path: Path, size: int) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    width, height = image.size
    side = min(width, height)
    left = (width - side) // 2
    top = (height - side) // 2
    crop = image.crop((left, top, left + side, top + side)).resize((size, size), Image.Resampling.BILINEAR)
    return np.asarray(crop, dtype=np.uint8)


def test_leaf_samples_keep_their_cards():
    payload = json.loads(MODEL.read_text(encoding="utf-8"))
    size = int(payload["input_size"])
    for name, (action, label) in EXPECTED.items():
        decision = score_rgb(_frame(SAMPLES / name, size), payload)
        assert decision["action"] == action, name
        assert decision["label"] == label, name
        if label != "healthy":
            assert decision["treatment"] is True


def test_soil_sample_asks_for_a_retake():
    payload = json.loads(MODEL.read_text(encoding="utf-8"))
    decision = score_rgb(_frame(SAMPLES / "soil.png", int(payload["input_size"])), payload)
    assert decision["action"] == "retake"
    assert decision["label"] is None
    assert "no_leaf" in decision["reasons"]


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_rust_sample_matches_the_browser_scorer(tmp_path: Path):
    payload = json.loads(MODEL.read_text(encoding="utf-8"))
    image = _frame(SAMPLES / "real_rust.png", int(payload["input_size"]))
    expected = score_rgb(image, payload)
    case_path = tmp_path / "case.json"
    case_path.write_text(
        json.dumps({"rgb": image.reshape(-1).astype(int).tolist(), "width": int(image.shape[1]), "height": int(image.shape[0])}),
        encoding="utf-8",
    )
    completed = subprocess.run(
        ["node", str(ROOT / "web" / "infer.js"), str(case_path), str(MODEL)],
        check=True,
        capture_output=True,
        text=True,
    )
    got = json.loads(completed.stdout)
    assert got["action"] == expected["action"]
    assert got["label"] == expected["label"]
    assert got["reasons"] == expected["reasons"]
    assert got["confidence"] == pytest.approx(expected["confidence"], abs=1e-4)
