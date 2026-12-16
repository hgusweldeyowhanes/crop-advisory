"""The browser scorer must agree with the Python scorer on the same pixels."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from cropadv.features import quality_features
from cropadv.gates import decide_image
from cropadv.gates import GateConfig
from cropadv.images import make_photo
from cropadv.leafnet import net_from_model, score_rgb
from cropadv.net import TinyLeafNet, dequantize, quantize_array
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "web" / "model" / "model.json"


def _net_from_file(payload: dict) -> TinyLeafNet:
    spec = payload["weights"]["w"]
    codes = np.array(spec["codes"], dtype=np.int32).reshape(spec["shape"])
    return TinyLeafNet(w=dequantize(codes, spec["scale"]), b=np.array(payload["weights"]["b"], dtype=np.float64))


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
@pytest.mark.skipif(not MODEL.exists(), reason="run the study to export web/model/model.json")
def test_phone_matches_python(tmp_path: Path):
    payload = json.loads(MODEL.read_text(encoding="utf-8"))
    if payload.get("kind") == "leafcnn":
        _parity_leaf(payload, tmp_path)
        return
    if payload.get("kind") == "colorgrid":
        _parity_color(payload, tmp_path)
        return
    net = _net_from_file(payload)
    # The file stores int8 codes. Rebuilding must be stable.
    again, scale = quantize_array(net.w, 8)
    assert scale == pytest.approx(payload["weights"]["w"]["scale"])
    assert again.reshape(-1).tolist() == payload["weights"]["w"]["codes"]
    gates = GateConfig.from_dict(payload["gates"])
    rng = np.random.default_rng(5)
    photo = make_photo(rng, "leaf_rust", "lab", "parity")
    expected = decide_image(net, photo.image, gates)
    measures = quality_features(photo.image)
    case = {
        "rgb": photo.image.reshape(-1).astype(int).tolist(),
        "width": 96,
        "height": 96,
    }
    case_path = tmp_path / "case.json"
    case_path.write_text(json.dumps(case), encoding="utf-8")
    completed = subprocess.run(
        ["node", str(ROOT / "web" / "infer.js"), str(case_path), str(MODEL)],
        check=True,
        capture_output=True,
        text=True,
    )
    got = json.loads(completed.stdout)
    for key, value in measures.items():
        assert got["quality"][key] == pytest.approx(value, abs=1e-6)
    assert got["action"] == expected.action
    assert got["top_label"] == expected.top_label
    assert got["reasons"] == expected.reasons
    assert got["confidence"] == pytest.approx(expected.confidence, abs=1e-6)


def _parity_color(payload: dict, tmp_path: Path) -> None:
    spec = payload["weights"]["w"]
    codes = np.array(spec["codes"], dtype=np.int32).reshape(spec["shape"])
    weight = codes.astype(np.float64) * float(spec["scale"])
    again, scale = quantize_array(weight, 8)
    assert scale == pytest.approx(spec["scale"])
    assert again.reshape(-1).tolist() == spec["codes"]
    rng = np.random.default_rng(5)
    image = rng.integers(0, 255, size=(payload["input_size"], payload["input_size"], 3), dtype=np.uint8)
    expected = score_rgb(image, payload)
    case = {"rgb": image.reshape(-1).astype(int).tolist(), "width": int(image.shape[1]), "height": int(image.shape[0])}
    case_path = tmp_path / "case.json"
    case_path.write_text(json.dumps(case), encoding="utf-8")
    completed = subprocess.run(
        ["node", str(ROOT / "web" / "infer.js"), str(case_path), str(MODEL)],
        check=True,
        capture_output=True,
        text=True,
    )
    got = json.loads(completed.stdout)
    for key, value in expected["quality"].items():
        assert got["quality"][key] == pytest.approx(value, abs=1e-6)
    assert got["action"] == expected["action"]
    assert got["top_label"] == expected["top_label"]
    assert got["reasons"] == expected["reasons"]
    assert got["confidence"] == pytest.approx(expected["confidence"], abs=1e-4)


def _parity_leaf(payload: dict, tmp_path: Path) -> None:
    net = net_from_model(payload)
    layers = (
        (net.w1, payload["layers"][0]["w"]),
        (net.w2, payload["layers"][1]["w"]),
        (net.w3, payload["layers"][2]["w"]),
        (net.w4, payload["head"]["w"]),
    )
    for weight, spec in layers:
        again, scale = quantize_array(weight, 8)
        assert scale == pytest.approx(spec["scale"])
        assert again.reshape(-1).tolist() == spec["codes"]
    rng = np.random.default_rng(5)
    image = rng.integers(0, 255, size=(payload["input_size"], payload["input_size"], 3), dtype=np.uint8)
    expected = score_rgb(image, payload)
    case = {"rgb": image.reshape(-1).astype(int).tolist(), "width": int(image.shape[1]), "height": int(image.shape[0])}
    case_path = tmp_path / "case.json"
    case_path.write_text(json.dumps(case), encoding="utf-8")
    completed = subprocess.run(
        ["node", str(ROOT / "web" / "infer.js"), str(case_path), str(MODEL)],
        check=True,
        capture_output=True,
        text=True,
    )
    got = json.loads(completed.stdout)
    for key, value in expected["quality"].items():
        assert got["quality"][key] == pytest.approx(value, abs=1e-6)
    assert got["action"] == expected["action"]
    assert got["top_label"] == expected["top_label"]
    assert got["reasons"] == expected["reasons"]
    assert got["confidence"] == pytest.approx(expected["confidence"], abs=1e-4)
