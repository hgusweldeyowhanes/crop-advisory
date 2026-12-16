"""The real-leaf network has to be able to learn a simple color split."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cropadv.leafnet import _accuracy, fit_leaf, score_rgb


def test_leafnet_learns_solid_colors():
    rng = np.random.default_rng(3)
    colors = (
        (40, 140, 50),
        (220, 210, 150),
        (210, 100, 30),
        (50, 35, 30),
        (150, 80, 40),
    )
    frames = []
    labels = []
    for cls, color in enumerate(colors):
        for _ in range(4):
            noise = rng.integers(0, 12, size=(64, 64, 3), dtype=np.int16)
            frames.append(np.clip(np.array(color, dtype=np.int16) + noise, 0, 255).astype(np.uint8))
            labels.append(cls)
    images = np.stack(frames)
    targets = np.array(labels, dtype=np.int64)
    net, losses = fit_leaf(
        images,
        targets,
        np.arange(len(targets)),
        epochs=14,
        batch_size=10,
        lr=0.004,
        seed=3,
        per_class=4,
    )
    accuracy, _probs, _pooled = _accuracy(net, images, targets)
    assert losses[-1] < losses[0] - 0.3
    assert accuracy >= 0.75


def test_yellow_spots_are_not_called_healthy():
    model_path = Path(__file__).resolve().parents[1] / "web" / "model" / "model.json"
    payload = json.loads(model_path.read_text(encoding="utf-8"))
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[:, :] = (45, 140, 55)
    image[8:20, 10:24] = (210, 160, 40)
    image[30:44, 36:52] = (220, 150, 35)
    image[48:58, 18:30] = (200, 145, 30)
    decision = score_rgb(image, payload)
    assert decision["action"] != "advise" or decision["label"] != "healthy"
