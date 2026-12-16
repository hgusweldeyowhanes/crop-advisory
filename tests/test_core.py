"""Gates, retrieval, queue, and a gradient check. The full study is separate."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cropadv.features import quality_features, to_chw
from cropadv.gates import quality_reasons
from cropadv.images import heavy_blur, make_photo, make_split
from cropadv.net import conv2d, conv2d_backward, fit_net
from cropadv.queue_store import ReviewQueue
from cropadv.rag import Retriever, card_for
from cropadv.study import _calibrate_quality


def test_conv_weight_gradient_matches_finite_difference():
    rng = np.random.default_rng(0)
    images = rng.normal(size=(2, 3, 8, 8))
    weight = rng.normal(scale=0.1, size=(4, 3, 3, 3))
    bias = np.zeros(4)
    output, cache = conv2d(images, weight, bias)
    upstream = rng.normal(size=output.shape)
    _, grad_w, _ = conv2d_backward(upstream, weight, cache)
    eps = 1e-4
    bumped = weight.copy()
    bumped[0, 1, 2, 2] += eps
    output2, _ = conv2d(images, bumped, bias)
    numeric = np.sum((output2 - output) * upstream) / eps
    assert grad_w[0, 1, 2, 2] == pytest.approx(numeric, rel=1e-3, abs=1e-4)


def test_loss_falls_on_a_tiny_lab_set():
    photos = make_split(4, 12, split="train", condition="lab")
    images = np.stack([to_chw(photo.image) for photo in photos])
    index = {name: i for i, name in enumerate(["healthy", "leaf_rust", "berry_disease", "brown_eye_spot", "leaf_miner"])}
    targets = np.array([index[photo.label] for photo in photos])
    net, losses = fit_net(images, targets, epochs=24, batch_size=20, lr=0.35, seed=4)
    assert losses[-1] < losses[0] - 0.4
    probs, _ = net.predict_proba(images)
    accuracy = float((probs.argmax(1) == targets).mean())
    assert accuracy >= 0.8


def test_sharp_lab_passes_and_heavy_blur_is_rejected():
    photos = make_split(3, 8, split="train", condition="lab")
    gates = _calibrate_quality(photos)
    sharp = quality_features(photos[0].image)
    assert "blur" not in quality_reasons(sharp, gates)
    blurred = quality_features(heavy_blur(photos[0].image, 4))
    assert "blur" in quality_reasons(blurred, gates)


def test_soil_and_grass_fail_the_framing_gate():
    photos = make_split(3, 4, split="train", condition="lab")
    gates = _calibrate_quality(photos)
    soil = make_photo(np.random.default_rng(1), "soil", "ood", "test")
    grass = make_photo(np.random.default_rng(2), "grass_mat", "ood", "test")
    assert "no_leaf" in quality_reasons(quality_features(soil.image), gates)
    assert "not_single_leaf" in quality_reasons(quality_features(grass.image), gates)


def test_rust_card_and_amharic_search():
    card = card_for("leaf_rust")
    assert card is not None
    assert "Hemileia" in card["pathogen_en"]
    assert "ዝገት" in card["name_am"]
    hits = Retriever().search("orange powder underside rust", limit=3)
    assert hits
    assert hits[0]["id"] == "leaf_rust"
    amharic = Retriever().search("የቡና ቅጠል ዝገት", limit=3)
    assert amharic
    assert amharic[0]["id"] == "leaf_rust"


def test_queue_round_trip(tmp_path: Path):
    queue = ReviewQueue(tmp_path / "queue.sqlite")
    saved = queue.add({"label": "leaf_rust", "confidence": 0.42, "reasons": ["low_confidence"], "note": "north block"})
    pending = queue.list(status="pending")
    assert pending[0]["id"] == saved["id"]
    assert pending[0]["note"] == "north block"
    acked = queue.ack(saved["id"])
    assert acked is not None
    assert acked["status"] == "synced"
    assert queue.list(status="pending") == []
    queue.close()
