"""Train the leaf nets, calibrate gates on unlabeled field photos, score the test split.

The test seed is never used to pick a threshold.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from cropadv.constants import (
    CAL_SEED,
    CLASSES,
    OOD_LABELS,
    TEST_SEED,
    TRAIN_SEED,
)
from cropadv.features import quality_features, to_chw
from cropadv.gates import (
    GateConfig,
    argmax_decision,
    decide_image,
    fit_prototypes,
    lab_radius,
    quality_reasons,
)
from cropadv.images import heavy_blur, make_photo, make_split
from cropadv.net import TinyLeafNet, fit_net, net_nbytes, quantized_net
from cropadv.rag import load_manuals

FULL = {
    "per_train": 64,
    "per_cal": 28,
    "per_test": 36,
    "epochs": 24,
    "batch_size": 32,
    "lr": 0.35,
}
QUICK = {
    "per_train": 24,
    "per_cal": 8,
    "per_test": 10,
    "epochs": 12,
    "batch_size": 24,
    "lr": 0.35,
}


def project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").exists() and (parent / "src" / "cropadv").exists():
            return parent
    return here.parents[2]


def run_study(*, quick: bool = False, root: Path | None = None) -> dict:
    root = root or project_root()
    cfg = QUICK if quick else FULL
    print(f"study mode {'quick' if quick else 'full'}  train={cfg['per_train']} epochs={cfg['epochs']}")

    lab_train = make_split(TRAIN_SEED, cfg["per_train"], split="train", condition="lab")
    field_train = make_split(TRAIN_SEED + 17, cfg["per_train"], split="train", condition="field")
    lab_cal = make_split(CAL_SEED, cfg["per_cal"], split="cal", condition="lab")
    field_cal = make_split(CAL_SEED + 3, cfg["per_cal"], split="cal", condition="field")

    lab_net, lab_loss = _train(lab_train, cfg, TRAIN_SEED)
    aug_photos = lab_train + field_train
    aug_net, aug_loss = _train(aug_photos, cfg, TRAIN_SEED + 99)
    print(f"lab loss {lab_loss[0]:.3f} -> {lab_loss[-1]:.3f}")
    print(f"aug loss {aug_loss[0]:.3f} -> {aug_loss[-1]:.3f}")

    image_gates = _calibrate_quality(lab_train)
    lab_gates = _attach_prototypes(lab_net, lab_train, field_cal, image_gates)
    aug_gates = _attach_prototypes(aug_net, lab_train, field_cal, image_gates)
    print(
        f"gates blur>={image_gates.blur_min:.1f} luma {image_gates.luma_min:.1f}-{image_gates.luma_max:.1f} "
        f"glare<={image_gates.glare_max:.3f} proto lab {lab_gates.proto_max:.2f} aug {aug_gates.proto_max:.2f}"
    )

    test_lab = make_split(TEST_SEED, cfg["per_test"], split="test", condition="lab")
    test_field = make_split(TEST_SEED + 5, cfg["per_test"], split="test", condition="field")
    test_ood = make_split(TEST_SEED + 9, cfg["per_test"], split="test", condition="ood", labels=OOD_LABELS)
    photos = test_lab + test_field + test_ood

    systems = {
        "lab_argmax": (lab_net, lab_gates, False),
        "lab_gated": (lab_net, lab_gates, True),
        "aug_argmax": (aug_net, aug_gates, False),
        "aug_gated": (aug_net, aug_gates, True),
        "aug_gated_int8": (quantized_net(aug_net, 8), aug_gates, True),
        "aug_gated_int4": (quantized_net(aug_net, 4), aug_gates, True),
        "lab_gated_int8": (quantized_net(lab_net, 8), lab_gates, True),
        "lab_gated_int4": (quantized_net(lab_net, 4), lab_gates, True),
    }
    # Confidence sweep uses the lab model so the research question stays on one set of weights.
    sweep = {}
    for conf in (0.40, 0.50, 0.60, 0.75, 0.90):
        varied = _clone_gates(lab_gates, conf_min=conf)
        sweep[f"{conf:.2f}"] = _metrics(photos, lab_net, varied, gated=True)

    scored = {name: _metrics(photos, net, gates, gated=gated) for name, (net, gates, gated) in systems.items()}
    footprint = _footprint(aug_net, photos)
    summary = {
        "question": (
            "How much does confidence-threshold gating combined with domain-specific "
            "image quality filtering reduce false-positive treatment recommendations "
            "on noisy field photos, compared with a standard lab-trained classifier?"
        ),
        "crop": "arabica coffee",
        "classes": list(CLASSES),
        "ood": list(OOD_LABELS),
        "quick": quick,
        "config": cfg,
        "protocol": {
            "train": "Lab photos only for lab_* systems. aug_* also sees field augmentations.",
            "calibration": "Quality thresholds from lab photos and a heavy-blur reference. Prototype radius raised on unlabeled field photos until 70% of well-framed field photos sit inside it. Test seed is held out.",
            "fptr": "Share of photos where the app recommends a disease treatment and the photo is not that disease. Abstaining is not a treatment. Any treatment on an out-of-distribution photo counts.",
            "ood_rejection": "Share of soil, shadow, sky, weed, grass, and unseen-magenta photos that are retake or review.",
            "field_lab_drop": "Ungated top-1 accuracy on lab photos minus ungated top-1 accuracy on field photos.",
            "selective_accuracy": "Top-1 accuracy only on photos the gate agreed to advise.",
        },
        "training": {"lab_loss": lab_loss, "aug_loss": aug_loss},
        "gates": {"lab": lab_gates.to_dict(), "aug": aug_gates.to_dict()},
        "systems": scored,
        "confidence_sweep_lab_gated": sweep,
        "footprint": footprint,
        "primary": _primary(scored, footprint),
    }

    results = root / "results"
    results.mkdir(exist_ok=True)
    (results / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (results / "STUDY.md").write_text(_study_markdown(summary), encoding="utf-8")
    _write_hard_split(root, test_field, aug_net, aug_gates)
    _export_phone(root, lab_net, lab_gates, summary)
    _save_samples(root / "web" / "samples")
    _save_icons(root / "web" / "icons")
    print(
        "primary FPTR "
        f"{summary['primary']['fptr_baseline']:.3f} -> {summary['primary']['fptr_gated']:.3f}  "
        f"OOD reject {summary['primary']['ood_rejection_baseline']:.3f} -> {summary['primary']['ood_rejection_gated']:.3f}"
    )
    return summary


def _train(photos, cfg: dict, seed: int) -> tuple[TinyLeafNet, list[float]]:
    images = np.stack([to_chw(photo.image) for photo in photos], axis=0)
    index = {name: i for i, name in enumerate(CLASSES)}
    targets = np.array([index[photo.label] for photo in photos], dtype=np.int64)
    net, losses = fit_net(
        images,
        targets,
        epochs=cfg["epochs"],
        batch_size=cfg["batch_size"],
        lr=cfg["lr"],
        seed=seed,
    )
    return net, [round(value, 5) for value in losses]


def _calibrate_quality(lab_photos) -> GateConfig:
    measures = [quality_features(photo.image) for photo in lab_photos]
    sharp = np.array([item["blur"] for item in measures])
    sample = lab_photos[:: max(len(lab_photos) // 24, 1)][:24]
    heavy = np.array([quality_features(heavy_blur(photo.image, 4))["blur"] for photo in sample])
    # Midpoint between a soft lab photo and a badly blurred one.
    blur_min = float((np.percentile(sharp, 8) + np.percentile(heavy, 90)) / 2.0)
    luma = np.array([item["luma"] for item in measures])
    contrast = np.array([item["contrast"] for item in measures])
    glare = np.array([item["glare"] for item in measures])
    return GateConfig(
        blur_min=blur_min,
        luma_min=float(np.percentile(luma, 2) * 0.62),
        luma_max=float(max(190.0, np.percentile(luma, 99) * 1.85)),
        glare_max=float(np.percentile(glare, 99) + 0.045),
        contrast_min=float(np.percentile(contrast, 5) * 0.22),
        prototypes=np.zeros((len(CLASSES), 48)),
    )


def _attach_prototypes(net: TinyLeafNet, lab_photos, field_photos, image_gates: GateConfig) -> GateConfig:
    images = np.stack([to_chw(photo.image) for photo in lab_photos], axis=0)
    index = {name: i for i, name in enumerate(CLASSES)}
    targets = np.array([index[photo.label] for photo in lab_photos], dtype=np.int64)
    _, pooled = net.forward(images)
    prototypes = fit_prototypes(pooled, targets)
    radius = lab_radius(pooled, targets, prototypes)
    distances = []
    framed = []
    for photo in field_photos:
        measures = quality_features(photo.image)
        framed.append(not quality_reasons(measures, image_gates))
        tensor = to_chw(photo.image)[None, ...]
        _, pool = net.forward(tensor)
        delta = prototypes - pool[0]
        distances.append(float(np.min(np.sqrt(np.sum(delta * delta, axis=1)))))
    scale = _coverage_scale(np.array(distances), np.array(framed), radius)
    gates = _clone_gates(image_gates)
    gates.prototypes = prototypes
    gates.proto_max = radius * scale
    return gates


def _coverage_scale(distances: np.ndarray, framed: np.ndarray, radius: float) -> float:
    """Smallest scale so 70% of well-framed field photos fall inside the lab radius."""
    eligible = distances[framed] if framed.any() else distances
    if len(eligible) == 0:
        return 1.0
    for scale in np.linspace(1.0, 12.0, 45):
        if float(np.mean(eligible <= radius * scale)) >= 0.70:
            return float(scale)
    return 12.0


def _clone_gates(gates: GateConfig, **changes) -> GateConfig:
    payload = gates.to_dict()
    payload.update(changes)
    return GateConfig.from_dict(payload)


def _metrics(photos, net: TinyLeafNet, gates: GateConfig, gated: bool) -> dict:
    rows = []
    for photo in photos:
        if gated:
            decision = decide_image(net, photo.image, gates)
        else:
            decision = argmax_decision(net, photo.image, gates)
        rows.append((photo, decision))

    def take(condition: str | None = None, ood: bool | None = None):
        chosen = []
        for photo, decision in rows:
            if condition is not None and photo.condition != condition:
                continue
            if ood is True and photo.condition != "ood":
                continue
            if ood is False and photo.condition == "ood":
                continue
            chosen.append((photo, decision))
        return chosen

    def top1(pairs) -> float:
        if not pairs:
            return 0.0
        hit = sum(decision.top_label == photo.label for photo, decision in pairs)
        return hit / len(pairs)

    def fptr(pairs) -> float:
        if not pairs:
            return 0.0
        bad = 0
        for photo, decision in pairs:
            if not decision.treatment:
                continue
            if photo.condition == "ood" or decision.label != photo.label:
                bad += 1
        return bad / len(pairs)

    def reject_rate(pairs) -> float:
        if not pairs:
            return 0.0
        return sum(decision.action in {"retake", "review"} for _, decision in pairs) / len(pairs)

    def selective(pairs) -> dict:
        advised = [(photo, decision) for photo, decision in pairs if decision.action == "advise"]
        if not advised:
            return {"coverage": 0.0, "selective_accuracy": None, "advised": 0}
        correct = sum(decision.label == photo.label for photo, decision in advised)
        return {
            "coverage": len(advised) / len(pairs),
            "selective_accuracy": correct / len(advised),
            "advised": len(advised),
        }

    field = take("field")
    lab = take("lab")
    ood = take(ood=True)
    stream = field + ood
    hard = {"heavy_blur", "glare", "underexposed"}
    usable = [pair for pair in field if not hard.intersection(pair[0].degradations)]
    reason_counts: dict[str, int] = {}
    for _, decision in stream:
        for reason in decision.reasons:
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
    return {
        "n_lab": len(lab),
        "n_field": len(field),
        "n_ood": len(ood),
        "lab_top1": round(top1(lab), 4),
        "field_top1": round(top1(field), 4),
        "field_lab_drop": round(top1(lab) - top1(field), 4),
        "fptr_field_and_ood": round(fptr(stream), 4),
        "fptr_field": round(fptr(field), 4),
        "fptr_ood": round(fptr(ood), 4),
        "ood_rejection": round(reject_rate(ood), 4),
        "field_selective": selective(field),
        "field_usable": {"n": len(usable), "top1": round(top1(usable), 4), **selective(usable), "fptr": round(fptr(usable), 4)},
        "lab_selective": selective(lab),
        "reason_counts_field_and_ood": reason_counts,
        "ood_by_label": {
            label: {
                "n": len(group),
                "rejection": round(reject_rate(group), 4),
                "fptr": round(fptr(group), 4),
            }
            for label in sorted({photo.label for photo, _ in ood})
            for group in [[pair for pair in ood if pair[0].label == label]]
        },
    }


def _primary(scored: dict, footprint: dict) -> dict:
    base = scored["lab_argmax"]
    gated = scored["lab_gated"]
    shipped = scored["lab_gated_int8"]
    float_sel = gated["field_selective"]["selective_accuracy"]
    int8_sel = shipped["field_selective"]["selective_accuracy"]
    return {
        "baseline": "lab_argmax",
        "gated": "lab_gated",
        "shipped": "lab_gated_int8",
        "fptr_baseline": base["fptr_field_and_ood"],
        "fptr_gated": gated["fptr_field_and_ood"],
        "fptr_reduction": round(base["fptr_field_and_ood"] - gated["fptr_field_and_ood"], 4),
        "ood_rejection_baseline": base["ood_rejection"],
        "ood_rejection_gated": gated["ood_rejection"],
        "lab_top1": base["lab_top1"],
        "field_top1": base["field_top1"],
        "field_lab_drop": base["field_lab_drop"],
        "aug_field_top1": scored["aug_argmax"]["field_top1"],
        "aug_lab_top1": scored["aug_argmax"]["lab_top1"],
        "shipped_fptr": shipped["fptr_field_and_ood"],
        "shipped_ood_rejection": shipped["ood_rejection"],
        "shipped_field_coverage": shipped["field_selective"]["coverage"],
        "shipped_field_selective_accuracy": int8_sel,
        "shipped_usable_coverage": shipped["field_usable"]["coverage"],
        "shipped_usable_selective_accuracy": shipped["field_usable"]["selective_accuracy"],
        "quant_drop_int8": None if float_sel is None or int8_sel is None else round(float_sel - int8_sel, 4),
        "quant_drop_int4": _quant_drop(scored, "lab_gated_int4"),
        "model_bytes_int8": footprint["int8_bytes"],
        "under_15mb": footprint["int8_bytes"] < 15 * 1024 * 1024,
    }


def _quant_drop(scored: dict, name: str):
    left = scored["lab_gated"]["field_selective"]["selective_accuracy"]
    right = scored[name]["field_selective"]["selective_accuracy"]
    if left is None or right is None:
        return None
    return round(left - right, 4)


def _footprint(net: TinyLeafNet, photos) -> dict:
    sample = np.stack([to_chw(photo.image) for photo in photos[:24]], axis=0)
    start = time.perf_counter()
    repeats = 8
    for _ in range(repeats):
        net.forward(sample)
    elapsed = time.perf_counter() - start
    per_image_ms = (elapsed / (repeats * len(sample))) * 1000
    return {
        "float32_bytes": int(net.w.nbytes + net.b.nbytes),
        "int8_bytes": net_nbytes(net, 8),
        "int4_bytes": net_nbytes(net, 4),
        "parameters": int(net.w.size + net.b.size),
        "python_ms_per_image": round(per_image_ms, 3),
        "input": "32x32 RGB",
        "note": "Bytes are the synthetic study weights, not the BRACOL phone model and not a MobileNet file.",
    }


def _write_hard_split(root: Path, field_photos, net: TinyLeafNet, gates: GateConfig) -> None:
    hard_dir = root / "data" / "splits"
    hard_dir.mkdir(parents=True, exist_ok=True)
    examples = root / "data" / "hard_field"
    examples.mkdir(parents=True, exist_ok=True)
    flags = {"heavy_blur", "glare", "underexposed", "clutter"}
    lines = []
    saved = 0
    for index, photo in enumerate(field_photos):
        if not flags.intersection(photo.degradations):
            continue
        decision = decide_image(net, photo.image, gates)
        record = {
            "id": f"hard_{index:04d}",
            "label": photo.label,
            "degradations": list(photo.degradations),
            "quality": decision.quality,
            "action": decision.action,
            "top_label": decision.top_label,
            "reasons": decision.reasons,
            "confidence": decision.confidence,
        }
        lines.append(json.dumps(record))
        if saved < 12:
            Image.fromarray(photo.image).save(examples / f"{record['id']}_{photo.label}.png")
            saved += 1
    (hard_dir / "hard_field.jsonl").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _export_phone(root: Path, net: TinyLeafNet, gates: GateConfig, summary: dict) -> None:
    web = root / "web"
    model_dir = web / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    kb = web / "kb"
    kb.mkdir(parents=True, exist_ok=True)
    (kb / "manuals.json").write_text(json.dumps(load_manuals(), ensure_ascii=False, indent=2), encoding="utf-8")
    from cropadv.net import quantize_array

    codes, scale = quantize_array(net.w, 8)
    payload = {
        "name": "bunaguard-tinyleafnet",
        "version": 1,
        "quantize": "int8-weights",
        "architecture": "4x4 spatial RGB pool, int8 linear head",
        "classes": list(CLASSES),
        "input_size": 32,
        "source_size": 96,
        "color_shift": 0.12,
        "color_scale": 0.05,
        "weights": {
            "w": {"shape": list(codes.shape), "scale": scale, "codes": codes.reshape(-1).tolist()},
            "b": net.b.tolist(),
        },
        "gates": gates.to_dict(),
    }
    text = json.dumps(payload)
    (model_dir / "synthetic.json").write_text(text, encoding="utf-8")
    phone = model_dir / "model.json"
    keep_real = False
    if phone.exists():
        try:
            keep_real = json.loads(phone.read_text(encoding="utf-8")).get("kind") in {"leafcnn", "colorgrid"}
        except json.JSONDecodeError:
            keep_real = False
    if not keep_real:
        phone.write_text(text, encoding="utf-8")
    study = {
        "primary": summary["primary"],
        "systems": {
            key: {
                "lab_top1": value["lab_top1"],
                "field_top1": value["field_top1"],
                "field_lab_drop": value["field_lab_drop"],
                "fptr_field_and_ood": value["fptr_field_and_ood"],
                "ood_rejection": value["ood_rejection"],
                "field_selective": value["field_selective"],
                "field_usable": value["field_usable"],
                "ood_by_label": value["ood_by_label"],
            }
            for key, value in summary["systems"].items()
        },
        "confidence_sweep_lab_gated": summary["confidence_sweep_lab_gated"],
        "footprint": summary["footprint"],
        "question": summary["question"],
    }
    (web / "study.json").write_text(json.dumps(study, indent=2), encoding="utf-8")


def _save_samples(dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    specs = [
        ("lab_healthy", "healthy", "lab", 11),
        ("lab_rust", "leaf_rust", "lab", 12),
        ("lab_berry", "berry_disease", "lab", 13),
        ("lab_eye", "brown_eye_spot", "lab", 14),
        ("lab_miner", "leaf_miner", "lab", 15),
        ("field_rust", "leaf_rust", "field", 21),
        ("soil", "soil", "ood", 31),
        ("grass", "grass_mat", "ood", 32),
        ("magenta", "unseen_magenta", "ood", 33),
    ]
    for name, label, condition, seed in specs:
        photo = make_photo(np.random.default_rng(seed), label, condition, "sample")
        Image.fromarray(photo.image).save(dest / f"{name}.png")
    # A glare example and a blur example, searched so the sample button matches the lesson.
    glare = _first_with(40, "healthy", "field", "glare")
    blur = _first_with(80, "leaf_rust", "field", "heavy_blur")
    Image.fromarray(glare.image).save(dest / "glare.png")
    Image.fromarray(blur.image).save(dest / "blur.png")


def _first_with(seed: int, label: str, condition: str, flag: str):
    rng = np.random.default_rng(seed)
    for _ in range(80):
        photo = make_photo(rng, label, condition, "sample")
        if flag in photo.degradations:
            return photo
    return make_photo(np.random.default_rng(seed), label, condition, "sample")


def _save_icons(dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for size in (192, 512):
        image = Image.new("RGB", (size, size), "#163024")
        draw = ImageDraw.Draw(image)
        margin = int(size * 0.16)
        draw.ellipse((margin, margin, size - margin, size - margin), fill="#2f6b45")
        rust = size * 0.06
        for cx, cy in ((0.42, 0.46), (0.56, 0.40), (0.50, 0.58), (0.62, 0.54)):
            x = size * cx
            y = size * cy
            draw.ellipse((x - rust, y - rust, x + rust, y + rust), fill="#e07a3d")
        image.save(dest / f"icon-{size}.png")


def _study_markdown(summary: dict) -> str:
    primary = summary["primary"]
    foot = summary["footprint"]
    lines = [
        "# Buna Guard study notes",
        "",
        summary["question"],
        "",
        "Numbers below come from `python -m cropadv.study`. The test split is seeded and was not used to set thresholds.",
        "",
        "## Primary contrast",
        "",
        "Both rows use the lab-trained network. The gated row adds blur, light, framing, confidence, prototype distance, and symptom checks.",
        "",
        "| System | False-positive treatment rate | OOD rejection | Lab top-1 | Field top-1 | Field drop |",
        "| --- | --- | --- | --- | --- | --- |",
        (
            f"| Lab, no gate | {primary['fptr_baseline']:.3f} | {primary['ood_rejection_baseline']:.3f} | "
            f"{primary['lab_top1']:.3f} | {primary['field_top1']:.3f} | {primary['field_lab_drop']:.3f} |"
        ),
        (
            f"| Lab, gated | {primary['fptr_gated']:.3f} | {primary['ood_rejection_gated']:.3f} | "
            f"{summary['systems']['lab_gated']['lab_top1']:.3f} | {summary['systems']['lab_gated']['field_top1']:.3f} | "
            f"{summary['systems']['lab_gated']['field_lab_drop']:.3f} |"
        ),
        "",
        f"False-positive treatment rate change: {primary['fptr_reduction']:+.3f} (positive means fewer bad spray cards).",
        "",
        "## Synthetic study model",
        "",
        "These numbers are the lab-trained int8 network used in the study. The phone page loads the separate BRACOL color-grid model. Field-augmented training is reported above as `aug_*`.",
        "",
        f"- False-positive treatment rate: {primary['shipped_fptr']:.3f}",
        f"- OOD rejection: {primary['shipped_ood_rejection']:.3f}",
        f"- Field coverage (share that receive a card): {primary['shipped_field_coverage']:.3f}",
        f"- Selective accuracy on those cards: {primary['shipped_field_selective_accuracy']}",
        f"- Coverage on field photos without blur, glare, or underexposure: {primary['shipped_usable_coverage']:.3f}",
        f"- Selective accuracy on that usable slice: {primary['shipped_usable_selective_accuracy']:.3f}",
        f"- Int8 selective-accuracy drop versus float: {primary['quant_drop_int8']}",
        f"- Int4 selective-accuracy drop versus float: {primary['quant_drop_int4']}",
        "",
        "Training with field augmentations changes the ungated field top-1 from "
        f"{primary['field_top1']:.3f} to {primary['aug_field_top1']:.3f}, and the lab top-1 from "
        f"{primary['lab_top1']:.3f} to {primary['aug_lab_top1']:.3f}.",
        "",
        "## Footprint",
        "",
        f"- Parameters: {foot['parameters']}",
        f"- Float32 weights: {foot['float32_bytes']} bytes",
        f"- Int8 weights: {foot['int8_bytes']} bytes",
        f"- Int4 weights: {foot['int4_bytes']} bytes",
        f"- Python forward pass: {foot['python_ms_per_image']} ms per image",
        f"- Under the 15 MB budget: {primary['under_15mb']}",
        "",
        "The hard-field manifest is `data/splits/hard_field.jsonl`. Example frames are in `data/hard_field/`.",
        "",
        "These photos are synthetic. They are a reproducible stand-in for a PlantVillage-versus-field study, not a substitute for a labeled set of real farm photographs.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    run_study(quick=False)
