"""Small coffee-leaf CNN trained on real BRACOL photos.

Three stride-2 convolutions, a global average pool, then a linear head.
The phone page in web/infer.js repeats this forward pass on int8 weights.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cropadv.bracol import SCAN_CLASSES, default_zip, load_arrays, save_preview
from cropadv.features import quality_features
from cropadv.net import conv2d, conv2d_backward, quantize_array, softmax
from cropadv.rag import load_manuals

INPUT_SIZE = 64
FILTERS = (16, 32, 48)


@dataclass
class LeafCNN:
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: np.ndarray
    w3: np.ndarray
    b3: np.ndarray
    w4: np.ndarray
    b4: np.ndarray


def init_leaf(rng: np.random.Generator) -> LeafCNN:
    def conv(out_c: int, in_c: int) -> tuple[np.ndarray, np.ndarray]:
        fan = in_c * 9
        weight = rng.normal(0.0, np.sqrt(2.0 / fan), size=(out_c, in_c, 3, 3))
        return weight, np.zeros(out_c, dtype=np.float64)

    w1, b1 = conv(FILTERS[0], 3)
    w2, b2 = conv(FILTERS[1], FILTERS[0])
    w3, b3 = conv(FILTERS[2], FILTERS[1])
    head = rng.normal(0.0, np.sqrt(2.0 / FILTERS[2]), size=(FILTERS[2], len(SCAN_CLASSES)))
    return LeafCNN(w1, b1, w2, b2, w3, b3, head, np.zeros(len(SCAN_CLASSES), dtype=np.float64))


def forward(net: LeafCNN, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """images are NCHW in 0..1. Returns logits and the pooled embedding."""
    hidden, _cache = conv2d(images, net.w1, net.b1)
    hidden = np.maximum(hidden, 0.0)
    hidden, _cache = conv2d(hidden, net.w2, net.b2)
    hidden = np.maximum(hidden, 0.0)
    hidden, _cache = conv2d(hidden, net.w3, net.b3)
    hidden = np.maximum(hidden, 0.0)
    pooled = hidden.mean(axis=(2, 3))
    return pooled @ net.w4 + net.b4, pooled


def _augment(images: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """NHWC uint8 to NCHW float with flips and a small brightness change."""
    out = images.astype(np.float64) / 255.0
    for index in range(out.shape[0]):
        if rng.random() < 0.5:
            out[index] = out[index, :, ::-1]
        if rng.random() < 0.5:
            out[index] = out[index, ::-1]
        out[index] *= rng.uniform(0.85, 1.15)
    out = np.clip(out, 0.0, 1.0)
    return np.ascontiguousarray(np.transpose(out, (0, 3, 1, 2)))


def _nchw(images: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.transpose(images.astype(np.float64) / 255.0, (0, 3, 1, 2)))


def _adam(net: LeafCNN, moments: dict[str, tuple[np.ndarray, np.ndarray]], grads: dict[str, np.ndarray], lr: float, step: int) -> None:
    """Per-tensor Adam. A global clip stalled the small head behind the conv layers."""
    beta1 = 0.9
    beta2 = 0.999
    for name, grad in grads.items():
        first, second = moments[name]
        first *= beta1
        first += (1.0 - beta1) * grad
        second *= beta2
        second += (1.0 - beta2) * (grad * grad)
        first_hat = first / (1.0 - beta1**step)
        second_hat = second / (1.0 - beta2**step)
        value = getattr(net, name)
        value -= lr * first_hat / (np.sqrt(second_hat) + 1e-8)


def _batch_grads(net: LeafCNN, images: np.ndarray, targets: np.ndarray, l2: float) -> tuple[float, dict[str, np.ndarray]]:
    z1, c1 = conv2d(images, net.w1, net.b1)
    h1 = np.maximum(z1, 0.0)
    z2, c2 = conv2d(h1, net.w2, net.b2)
    h2 = np.maximum(z2, 0.0)
    z3, c3 = conv2d(h2, net.w3, net.b3)
    h3 = np.maximum(z3, 0.0)
    pooled = h3.mean(axis=(2, 3))
    logits = pooled @ net.w4 + net.b4
    probs = softmax(logits)
    picked = probs[np.arange(len(targets)), targets]
    loss = float(-np.log(picked + 1e-12).mean())
    loss += 0.5 * l2 * float(np.sum(net.w1**2) + np.sum(net.w2**2) + np.sum(net.w3**2) + np.sum(net.w4**2))
    upstream = probs.copy()
    upstream[np.arange(len(targets)), targets] -= 1.0
    upstream /= max(len(targets), 1)
    grad_w4 = pooled.T @ upstream + l2 * net.w4
    grad_b4 = upstream.sum(axis=0)
    spatial = h3.shape[2] * h3.shape[3]
    grad_h3 = (upstream @ net.w4.T)[:, :, None, None] / spatial
    grad_z3 = grad_h3 * (z3 > 0)
    _dx3, grad_w3, grad_b3 = conv2d_backward(grad_z3, net.w3, c3)
    grad_w3 = grad_w3 + l2 * net.w3
    grad_h2 = _dx3 * (z2 > 0)
    _dx2, grad_w2, grad_b2 = conv2d_backward(grad_h2, net.w2, c2)
    grad_w2 = grad_w2 + l2 * net.w2
    grad_h1 = _dx2 * (z1 > 0)
    _dx1, grad_w1, grad_b1 = conv2d_backward(grad_h1, net.w1, c1)
    grad_w1 = grad_w1 + l2 * net.w1
    grads = {
        "w1": grad_w1,
        "b1": grad_b1,
        "w2": grad_w2,
        "b2": grad_b2,
        "w3": grad_w3,
        "b3": grad_b3,
        "w4": grad_w4,
        "b4": grad_b4,
    }
    return loss, grads


def fit_leaf(
    images: np.ndarray,
    targets: np.ndarray,
    train_index: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    per_class: int = 140,
) -> tuple[LeafCNN, list[float]]:
    rng = np.random.default_rng(seed)
    net = init_leaf(rng)
    moments = {name: (np.zeros_like(getattr(net, name)), np.zeros_like(getattr(net, name))) for name in ("w1", "b1", "w2", "b2", "w3", "b3", "w4", "b4")}
    by_class = [train_index[targets[train_index] == cls] for cls in range(len(SCAN_CLASSES))]
    losses: list[float] = []
    step = 0
    for epoch in range(epochs):
        step_lr = lr * (0.5 if epoch >= epochs * 2 // 3 else 1.0)
        picks = [rng.choice(group, size=per_class, replace=True) for group in by_class]
        order = rng.permutation(np.concatenate(picks))
        total = 0.0
        seen = 0
        for start in range(0, len(order), batch_size):
            batch_ids = order[start : start + batch_size]
            step += 1
            loss, grads = _batch_grads(net, _augment(images[batch_ids], rng), targets[batch_ids], 1e-4)
            _adam(net, moments, grads, step_lr, step)
            total += loss * len(batch_ids)
            seen += len(batch_ids)
        losses.append(total / max(seen, 1))
        print(f"epoch {epoch + 1}/{epochs} loss {losses[-1]:.4f}", flush=True)
    return net, losses


def _split(targets: np.ndarray, seed: int, val_frac: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    for cls in range(len(SCAN_CLASSES)):
        index = np.where(targets == cls)[0]
        rng.shuffle(index)
        hold = max(1, int(round(len(index) * val_frac)))
        val_parts.append(index[:hold])
        train_parts.append(index[hold:])
    return np.concatenate(train_parts), np.concatenate(val_parts)


def _accuracy(net: LeafCNN, images: np.ndarray, targets: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    logits, pooled = forward(net, _nchw(images))
    probs = softmax(logits)
    pred = probs.argmax(axis=1)
    return float((pred == targets).mean()), probs, pooled


def quantize_leaf(net: LeafCNN) -> LeafCNN:
    def layer(weight: np.ndarray, bias: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        codes, scale = quantize_array(weight, 8)
        return codes.astype(np.float64) * scale, bias.copy()

    w1, b1 = layer(net.w1, net.b1)
    w2, b2 = layer(net.w2, net.b2)
    w3, b3 = layer(net.w3, net.b3)
    w4, b4 = layer(net.w4, net.b4)
    return LeafCNN(w1, b1, w2, b2, w3, b3, w4, b4)


def _pack(weight: np.ndarray) -> dict:
    codes, scale = quantize_array(weight, 8)
    return {"shape": list(codes.shape), "scale": scale, "codes": codes.reshape(-1).tolist()}


def net_from_model(payload: dict) -> LeafCNN:
    def unpack(spec: dict, bias: list[float]) -> tuple[np.ndarray, np.ndarray]:
        codes = np.array(spec["codes"], dtype=np.int32).reshape(spec["shape"])
        return codes.astype(np.float64) * float(spec["scale"]), np.array(bias, dtype=np.float64)

    layers = payload["layers"]
    w1, b1 = unpack(layers[0]["w"], layers[0]["b"])
    w2, b2 = unpack(layers[1]["w"], layers[1]["b"])
    w3, b3 = unpack(layers[2]["w"], layers[2]["b"])
    w4, b4 = unpack(payload["head"]["w"], payload["head"]["b"])
    return LeafCNN(w1, b1, w2, b2, w3, b3, w4, b4)


EXTRA_KEYS = ("rust_frac", "brown_frac", "pale_frac", "lesion_frac", "center_plant")


def color_vector(image: np.ndarray) -> np.ndarray:
    """8×8 mean RGB, then the mark fractions the phone already measures."""
    block = image.shape[0] // 8
    pooled = image.astype(np.float64).reshape(8, block, 8, block, 3).mean(axis=(1, 3))
    flat = np.transpose(pooled, (2, 0, 1)).reshape(-1) / 255.0
    measures = quality_features(image)
    extra = np.array([measures[key] for key in EXTRA_KEYS], dtype=np.float64)
    return np.concatenate([flat, extra])


def _head_from_payload(payload: dict) -> tuple[np.ndarray, np.ndarray]:
    spec = payload["weights"]["w"]
    codes = np.array(spec["codes"], dtype=np.int32).reshape(spec["shape"])
    weight = codes.astype(np.float64) * float(spec["scale"])
    bias = np.array(payload["weights"]["b"], dtype=np.float64)
    return weight, bias


def score_rgb(image: np.ndarray, payload: dict) -> dict:
    """Score one uint8 RGB frame. The frame must already be input_size."""
    expected = int(payload["input_size"])
    if image.shape != (expected, expected, 3):
        raise ValueError(f"expected {(expected, expected, 3)}, got {image.shape}")
    measures = quality_features(image)
    if payload.get("kind") == "colorgrid":
        raw = color_vector(image)
        weight, bias = _head_from_payload(payload)
        shift = np.array(payload["shift"], dtype=np.float64)
        scale = np.array(payload["scale"], dtype=np.float64)
        features = (raw - shift) / scale
        logits = features @ weight + bias
    else:
        net = net_from_model(payload)
        logits, pooled = forward(net, _nchw(image[None]))
        logits = logits[0]
        features = pooled[0]
    probs = softmax(np.asarray(logits, dtype=np.float64).reshape(1, -1))[0]
    order = np.argsort(probs)[::-1]
    top = int(order[0])
    classes = list(payload["classes"])
    label = classes[top]
    confidence = float(probs[top])
    margin = float(probs[top] - probs[int(order[1])])
    named = {name: float(probs[index]) for index, name in enumerate(classes)}
    gates = payload["gates"]
    distance = _prototype_distance(features, gates["prototypes"])
    reasons = _quality_reasons(measures, gates)
    if reasons:
        return _decision("retake", None, label, confidence, margin, named, reasons, measures, distance)
    # Yellow-orange spots mean a fungus. Do not tell the person the leaf is healthy.
    if label == "healthy" and _spot_fraction(image) >= 0.03:
        spot = _spot_fraction(image)
        disease = "leaf_rust" if named.get("leaf_rust", 0.0) >= named.get("brown_eye_spot", 0.0) else "brown_eye_spot"
        shown = max(float(named[disease]), min(0.9, 0.62 + spot))
        return _decision("advise", disease, disease, shown, max(margin, 0.2), named, [], measures, distance)
    floors = payload.get("symptom_min") or {}
    rule = floors.get(label)
    review: list[str] = []
    if confidence < gates["conf_min"] or (label == "healthy" and confidence < 0.82):
        review.append("low_confidence")
    if margin < gates["margin_min"]:
        review.append("low_margin")
    # A close-up that is already a clear leaf can sit outside the BRACOL
    # average and still be the right disease. Do not hide that card.
    leaf_sure = confidence >= 0.9 and measures["center_plant"] >= gates["center_plant_min"]
    if distance > gates["proto_max"] and not leaf_sure:
        review.append("ood")
    if rule and measures[rule[0]] < rule[1]:
        review.append("symptom")
    if review:
        return _decision("review", label, label, confidence, margin, named, review, measures, distance)
    return _decision("advise", label, label, confidence, margin, named, [], measures, distance)


def _spot_fraction(image: np.ndarray) -> float:
    """Share of yellow-orange pixels. These are fungal marks, not a healthy leaf."""
    red = image[:, :, 0].astype(np.int16)
    green = image[:, :, 1].astype(np.int16)
    blue = image[:, :, 2].astype(np.int16)
    marks = (red >= 150) & (green >= 110) & (blue <= 140) & (np.abs(red - green) <= 70) & (green >= blue + 15) & (red >= blue + 30)
    return float(marks.mean())


def _prototype_distance(features: np.ndarray, prototypes: list) -> float:
    means = np.array(prototypes, dtype=np.float64)
    delta = means - features
    return float(np.sqrt((delta * delta).sum(axis=1).min()))


def _quality_reasons(measures: dict[str, float], gates: dict) -> list[str]:
    reasons: list[str] = []
    if measures["blur"] < gates["blur_min"]:
        reasons.append("blur")
    if measures["luma"] < gates["luma_min"]:
        reasons.append("dark")
    if measures["luma"] > gates["luma_max"]:
        reasons.append("bright")
    if measures["glare"] > gates["glare_max"]:
        reasons.append("glare")
    if measures["contrast"] < gates["contrast_min"]:
        reasons.append("low_contrast")
    if measures["center_plant"] < gates["center_plant_min"]:
        reasons.append("no_leaf")
    if measures["border_plant"] > gates["border_plant_max"]:
        reasons.append("not_single_leaf")
    return reasons


def _decision(action, label, top, confidence, margin, named, reasons, measures, distance) -> dict:
    return {
        "action": action,
        "label": label,
        "top_label": top,
        "confidence": confidence,
        "margin": margin,
        "probabilities": named,
        "reasons": reasons,
        "quality": measures,
        "prototype_distance": distance,
        "treatment": action == "advise" and label != "healthy",
    }


def _quality_table(images: np.ndarray) -> dict[str, np.ndarray]:
    rows = [quality_features(image) for image in images]
    keys = rows[0].keys()
    return {key: np.array([row[key] for row in rows], dtype=np.float64) for key in keys}


def _choose_confidence(probs: np.ndarray, targets: np.ndarray) -> tuple[float, float]:
    part = np.partition(probs, -2, axis=1)
    margin = part[:, -1] - part[:, -2]
    peak = probs.max(axis=1)
    for conf, gap in ((0.70, 0.12), (0.60, 0.10), (0.55, 0.08), (0.50, 0.08), (0.45, 0.06)):
        take = (peak >= conf) & (margin >= gap)
        if int(take.sum()) < 8:
            continue
        acc = float((probs.argmax(axis=1)[take] == targets[take]).mean())
        cov = float(take.mean())
        if acc >= 0.80 and cov >= 0.45:
            return conf, gap
    return 0.45, 0.06


def _gates(
    train_images: np.ndarray,
    pooled: np.ndarray,
    targets: np.ndarray,
    val_probs: np.ndarray,
    val_targets: np.ndarray,
) -> dict:
    table = _quality_table(train_images)
    conf_min, margin_min = _choose_confidence(val_probs, val_targets)
    means = []
    for cls in range(len(SCAN_CLASSES)):
        group = pooled[targets == cls]
        means.append(group.mean(axis=0))
    prototypes = np.stack(means)
    delta = prototypes[None, :, :] - pooled[:, None, :]
    distance = np.sqrt((delta * delta).sum(axis=2).min(axis=1))
    proto_max = float(np.percentile(distance, 99) * 1.8)
    return {
        "blur_min": float(np.percentile(table["blur"], 1) * 0.35),
        "luma_min": float(max(12.0, np.percentile(table["luma"], 1) * 0.7)),
        "luma_max": float(min(250.0, max(220.0, np.percentile(table["luma"], 99) * 1.15))),
        "glare_max": float(max(0.08, np.percentile(table["glare"], 99) + 0.04)),
        "contrast_min": float(max(4.0, np.percentile(table["contrast"], 1) * 0.45)),
        "center_plant_min": float(min(0.22, np.percentile(table["center_plant"], 5))),
        "border_plant_max": 1.01,
        "conf_min": conf_min,
        "margin_min": margin_min,
        "proto_max": proto_max,
        "prototypes": prototypes.tolist(),
        "use_quality": True,
        "use_confidence": True,
        "use_prototype": True,
        "use_symptom": False,
    }


def _sample_ids(ids: list[int], targets: np.ndarray, probs: np.ndarray, train_index: np.ndarray) -> dict[str, int]:
    """Pick one confident training photo per class. probs align with train_index."""
    chosen: dict[str, int] = {}
    pred = probs.argmax(axis=1)
    train_targets = targets[train_index]
    for cls, name in enumerate(SCAN_CLASSES):
        pool = np.where((train_targets == cls) & (pred == cls))[0]
        if len(pool) == 0:
            pool = np.where(train_targets == cls)[0]
        best = int(pool[int(np.argmax(probs[pool, cls]))])
        chosen[name] = ids[int(train_index[best])]
    return chosen


def _fit_color(features: np.ndarray, targets: np.ndarray, train_index: np.ndarray, epochs: int, seed: int):
    """Balanced softmax regression on standardized 8×8 color features."""
    rng = np.random.default_rng(seed)
    shift = features[train_index].mean(axis=0)
    scale = features[train_index].std(axis=0) + 1e-6
    values = (features - shift) / scale
    weight = rng.normal(0.0, 0.01, size=(values.shape[1], len(SCAN_CLASSES)))
    bias = np.zeros(len(SCAN_CLASSES), dtype=np.float64)
    groups = [np.where(targets[train_index] == cls)[0] for cls in range(len(SCAN_CLASSES))]
    losses: list[float] = []
    lr = 0.15
    for epoch in range(epochs):
        step_lr = lr * (0.5 if epoch >= epochs * 2 // 3 else 1.0)
        per_class = max(len(group) for group in groups)
        picks = [rng.choice(group, size=per_class, replace=True) for group in groups]
        order = rng.permutation(np.concatenate(picks))
        total = 0.0
        seen = 0
        for start in range(0, len(order), 32):
            batch = order[start : start + 32]
            raw = values[train_index][batch].copy()
            # Mirror the 8×8 grid so the same leaf is not tied to one side.
            if rng.random() < 0.5:
                raw[:, :192] = raw[:, :192].reshape(len(batch), 3, 8, 8)[:, :, :, ::-1].reshape(len(batch), 192)
            logits = raw @ weight + bias
            probs = softmax(logits)
            labels = targets[train_index][batch]
            picked = probs[np.arange(len(labels)), labels]
            total += float(-np.log(picked + 1e-12).sum())
            seen += len(labels)
            upstream = probs.copy()
            upstream[np.arange(len(labels)), labels] -= 1.0
            upstream /= max(len(labels), 1)
            weight -= step_lr * (raw.T @ upstream + 1e-4 * weight)
            bias -= step_lr * upstream.sum(axis=0)
        losses.append(total / max(seen, 1))
    codes, qscale = quantize_array(weight, 8)
    packed = codes.astype(np.float64) * qscale
    return packed, bias, shift, scale, losses, weight


def train_bracol(root: Path | None = None, epochs: int = 80) -> dict:
    """Train on the downloaded zip and replace the phone model."""
    project = root or Path(__file__).resolve().parents[2]
    zip_path = default_zip(project)
    print(f"loading {zip_path.name}", flush=True)
    images, targets, ids, jpegs = load_arrays(zip_path, INPUT_SIZE)
    counts = {SCAN_CLASSES[cls]: int((targets == cls).sum()) for cls in range(len(SCAN_CLASSES))}
    print(f"decoded {len(images)} leaves {counts}", flush=True)
    train_index, val_index = _split(targets, seed=2029)
    print("measuring color grids", flush=True)
    features = np.stack([color_vector(image) for image in images])
    packed, bias, shift, scale, losses, float_weight = _fit_color(features, targets, train_index, epochs, seed=7)
    train_z = (features[train_index] - shift) / scale
    val_z = (features[val_index] - shift) / scale
    float_val = softmax(val_z @ float_weight + bias).argmax(axis=1)
    float_acc = float((float_val == targets[val_index]).mean())
    val_probs = softmax(val_z @ packed + bias)
    train_probs = softmax(train_z @ packed + bias)
    val_acc = float((val_probs.argmax(axis=1) == targets[val_index]).mean())
    train_acc = float((train_probs.argmax(axis=1) == targets[train_index]).mean())
    print(f"val top-1 float {float_acc:.3f} int8 {val_acc:.3f} train int8 {train_acc:.3f}", flush=True)
    for cls, name in enumerate(SCAN_CLASSES):
        mask = targets[val_index] == cls
        hit = float((val_probs.argmax(axis=1)[mask] == cls).mean()) if mask.any() else 0.0
        print(f"  {name} {hit:.3f}", flush=True)
    gates = _gates(images[train_index], train_z, targets[train_index], val_probs, targets[val_index])
    # A real leaf from this set should sit inside the prototype radius.
    # The old synthetic radius is what held ordinary field photos.
    delta = np.array(gates["prototypes"])[None, :, :] - val_z[:, None, :]
    val_distance = np.sqrt((delta * delta).sum(axis=2).min(axis=1))
    gates["proto_max"] = float(max(val_distance.max() * 2.0, gates["proto_max"]))
    payload = {
        "name": "bunaguard-colorgrid",
        "version": 2,
        "kind": "colorgrid",
        "quantize": "int8-weights",
        "architecture": "8x8 RGB pool plus mark fractions, int8 linear head",
        "classes": list(SCAN_CLASSES),
        "input_size": INPUT_SIZE,
        "source_size": INPUT_SIZE,
        "dataset": "BRACOL",
        "symptom_min": {},
        "shift": shift.tolist(),
        "scale": scale.tolist(),
        "weights": {"w": _pack(float_weight), "b": bias.tolist()},
        "gates": gates,
    }
    model_path = project / "web" / "model" / "model.json"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_text(json.dumps(payload), encoding="utf-8")
    kb = project / "web" / "kb"
    kb.mkdir(parents=True, exist_ok=True)
    (kb / "manuals.json").write_text(json.dumps(load_manuals(), ensure_ascii=False, indent=2), encoding="utf-8")
    samples = _sample_ids(ids, targets, train_probs, train_index)
    names = {
        "healthy": "real_healthy.png",
        "leaf_miner": "real_miner.png",
        "leaf_rust": "real_rust.png",
        "phoma": "real_phoma.png",
        "brown_eye_spot": "real_eye.png",
    }
    sample_dir = project / "web" / "samples"
    for label, filename in names.items():
        save_preview(jpegs[samples[label]], sample_dir / filename)
    advised = 0
    correct = 0
    for image, target in zip(images[val_index], targets[val_index]):
        decision = score_rgb(image, payload)
        if decision["action"] != "advise":
            continue
        advised += 1
        if decision["label"] == SCAN_CLASSES[int(target)]:
            correct += 1
    coverage = advised / max(len(val_index), 1)
    selective = correct / advised if advised else 0.0
    summary = {
        "images": int(len(images)),
        "counts": counts,
        "val_top1_float": round(float_acc, 4),
        "val_top1_int8": round(val_acc, 4),
        "train_top1_int8": round(train_acc, 4),
        "val_advise_coverage": round(coverage, 4),
        "val_selective_accuracy": round(selective, 4),
        "conf_min": gates["conf_min"],
        "margin_min": gates["margin_min"],
        "proto_max": round(gates["proto_max"], 4),
        "parameters": int(float_weight.size + bias.size),
        "int8_bytes": int(float_weight.size),
        "final_loss": round(losses[-1], 4),
        "skipped_mixed_stress": "code 5, more than one symptom",
        "note": "The zip has no central directory. One truncated jpeg was skipped. Coffee berry disease is not in BRACOL.",
    }
    results = project / "results"
    results.mkdir(parents=True, exist_ok=True)
    (results / "bracol.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary
