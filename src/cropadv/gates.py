"""Decide whether a photo may produce a treatment card.

Order of checks:
1. Exposure, blur, glare, and contrast.
2. Framing: one leaf or one berry cluster in the center.
3. Confidence and the gap between the top two classes.
4. Distance from the lab prototypes of the pooled features.
5. A symptom floor, so a disease name requires the matching mark.

A retake asks the person to shoot again. A review stores the case for an
agronomist and does not recommend a spray. Only "advise" may show a treatment.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from cropadv.constants import (
    BORDER_PLANT_MAX,
    CENTER_PLANT_MIN,
    CLASSES,
    CONF_MIN,
    DISEASE_LABELS,
    MARGIN_MIN,
    SYMPTOM_MIN,
)
from cropadv.features import quality_features
from cropadv.net import TinyLeafNet, softmax


@dataclass
class GateConfig:
    blur_min: float
    luma_min: float
    luma_max: float
    glare_max: float
    contrast_min: float
    center_plant_min: float = CENTER_PLANT_MIN
    border_plant_max: float = BORDER_PLANT_MAX
    conf_min: float = CONF_MIN
    margin_min: float = MARGIN_MIN
    proto_max: float = 1e9
    prototypes: np.ndarray = field(default_factory=lambda: np.zeros((len(CLASSES), 48)))
    use_quality: bool = True
    use_confidence: bool = True
    use_prototype: bool = True
    use_symptom: bool = True

    def to_dict(self) -> dict:
        return {
            "blur_min": self.blur_min,
            "luma_min": self.luma_min,
            "luma_max": self.luma_max,
            "glare_max": self.glare_max,
            "contrast_min": self.contrast_min,
            "center_plant_min": self.center_plant_min,
            "border_plant_max": self.border_plant_max,
            "conf_min": self.conf_min,
            "margin_min": self.margin_min,
            "proto_max": self.proto_max,
            "prototypes": self.prototypes.tolist(),
            "use_quality": self.use_quality,
            "use_confidence": self.use_confidence,
            "use_prototype": self.use_prototype,
            "use_symptom": self.use_symptom,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> GateConfig:
        prototypes = np.array(payload["prototypes"], dtype=np.float64)
        known = {key: payload[key] for key in payload if key != "prototypes"}
        return cls(prototypes=prototypes, **known)


@dataclass
class Decision:
    action: str  # advise | retake | review
    label: str | None
    top_label: str
    confidence: float
    margin: float
    probabilities: dict[str, float]
    reasons: list[str]
    quality: dict[str, float]
    prototype_distance: float
    treatment: bool

    def to_dict(self) -> dict:
        return {
            "action": self.action,
            "label": self.label,
            "top_label": self.top_label,
            "confidence": self.confidence,
            "margin": self.margin,
            "probabilities": self.probabilities,
            "reasons": self.reasons,
            "quality": self.quality,
            "prototype_distance": self.prototype_distance,
            "treatment": self.treatment,
        }


def quality_reasons(measures: dict[str, float], gates: GateConfig) -> list[str]:
    reasons: list[str] = []
    if measures["blur"] < gates.blur_min:
        reasons.append("blur")
    if measures["luma"] < gates.luma_min:
        reasons.append("dark")
    if measures["luma"] > gates.luma_max:
        reasons.append("bright")
    if measures["glare"] > gates.glare_max:
        reasons.append("glare")
    if measures["contrast"] < gates.contrast_min:
        reasons.append("low_contrast")
    if measures["center_plant"] < gates.center_plant_min:
        reasons.append("no_leaf")
    if measures["border_plant"] > gates.border_plant_max:
        reasons.append("not_single_leaf")
    return reasons


def symptom_ok(label: str, measures: dict[str, float]) -> bool:
    rule = SYMPTOM_MIN.get(label)
    if rule is None:
        return True
    key, floor = rule
    return measures[key] >= floor


def prototype_distance(pooled: np.ndarray, prototypes: np.ndarray) -> float:
    delta = prototypes - pooled.reshape(1, -1)
    return float(np.min(np.sqrt(np.sum(delta * delta, axis=1))))


def decide_from_parts(
    measures: dict[str, float],
    probabilities: np.ndarray,
    pooled: np.ndarray,
    gates: GateConfig,
) -> Decision:
    order = np.argsort(probabilities)[::-1]
    top = int(order[0])
    second = int(order[1])
    confidence = float(probabilities[top])
    margin = float(probabilities[top] - probabilities[second])
    label = CLASSES[top]
    distance = prototype_distance(pooled, gates.prototypes)
    named = {CLASSES[i]: float(probabilities[i]) for i in range(len(CLASSES))}
    reasons: list[str] = []

    if gates.use_quality:
        framing = quality_reasons(measures, gates)
        if framing:
            return Decision(
                action="retake",
                label=None,
                top_label=label,
                confidence=confidence,
                margin=margin,
                probabilities=named,
                reasons=framing,
                quality=measures,
                prototype_distance=distance,
                treatment=False,
            )

    if gates.use_confidence:
        if confidence < gates.conf_min:
            reasons.append("low_confidence")
        if margin < gates.margin_min:
            reasons.append("low_margin")
    if gates.use_prototype and distance > gates.proto_max:
        reasons.append("ood")
    if gates.use_symptom and label in DISEASE_LABELS and not symptom_ok(label, measures):
        reasons.append("symptom")

    if reasons:
        return Decision(
            action="review",
            label=label,
            top_label=label,
            confidence=confidence,
            margin=margin,
            probabilities=named,
            reasons=reasons,
            quality=measures,
            prototype_distance=distance,
            treatment=False,
        )

    return Decision(
        action="advise",
        label=label,
        top_label=label,
        confidence=confidence,
        margin=margin,
        probabilities=named,
        reasons=[],
        quality=measures,
        prototype_distance=distance,
        treatment=label != "healthy",
    )


def decide_image(net: TinyLeafNet, image: np.ndarray, gates: GateConfig) -> Decision:
    from cropadv.features import to_chw

    measures = quality_features(image)
    probs, pooled = net.predict_proba(to_chw(image)[None, ...])
    return decide_from_parts(measures, probs[0], pooled[0], gates)


def argmax_decision(net: TinyLeafNet, image: np.ndarray, gates: GateConfig) -> Decision:
    """Standard classifier: always advise the top class, gates ignored."""
    from cropadv.features import to_chw

    measures = quality_features(image)
    probs, pooled = net.predict_proba(to_chw(image)[None, ...])
    silent = GateConfig(
        blur_min=gates.blur_min,
        luma_min=gates.luma_min,
        luma_max=gates.luma_max,
        glare_max=gates.glare_max,
        contrast_min=gates.contrast_min,
        prototypes=gates.prototypes,
        proto_max=1e9,
        conf_min=0.0,
        margin_min=0.0,
        use_quality=False,
        use_confidence=False,
        use_prototype=False,
        use_symptom=False,
    )
    return decide_from_parts(measures, probs[0], pooled[0], silent)


def fit_prototypes(pooled: np.ndarray, targets: np.ndarray) -> np.ndarray:
    means = np.zeros((len(CLASSES), pooled.shape[1]), dtype=np.float64)
    for index in range(len(CLASSES)):
        rows = pooled[targets == index]
        means[index] = rows.mean(axis=0) if len(rows) else 0.0
    return means


def lab_radius(pooled: np.ndarray, targets: np.ndarray, prototypes: np.ndarray) -> float:
    distances = [prototype_distance(pooled[i], prototypes) for i in range(len(pooled))]
    # Distance to the nearest prototype, which for in-set lab shots is their own class.
    own = []
    for i, target in enumerate(targets):
        delta = pooled[i] - prototypes[int(target)]
        own.append(float(np.sqrt(np.sum(delta * delta))))
    if not own:
        return 1.0
    return float(np.percentile(own, 99))


def softmax_rows(logits: np.ndarray) -> np.ndarray:
    return softmax(logits)
