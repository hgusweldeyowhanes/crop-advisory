"""Synthetic coffee scouting photos.

Lab shots are clean and centered, like a studio leaf dataset.
Field shots add sun cast, blur, glare, underexposure, and soil clutter.
Out-of-distribution shots are soil, shadow, sky, weeds, or an unseen magenta spot.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cropadv.constants import CLASSES, OOD_LABELS, SOURCE_SIZE

SIZE = SOURCE_SIZE


@dataclass(frozen=True)
class Photo:
    image: np.ndarray  # uint8 HWC
    label: str
    condition: str  # lab | field | ood
    degradations: tuple[str, ...]
    split: str


def make_photo(rng: np.random.Generator, label: str, condition: str, split: str) -> Photo:
    if condition == "ood":
        image, degradations = _paint_ood(rng, label)
    else:
        image, degradations = _paint_crop(rng, label, condition)
    image = np.clip(image, 0, 255).astype(np.uint8)
    return Photo(image=image, label=label, condition=condition, degradations=degradations, split=split)


def make_split(
    seed: int,
    per_class: int,
    *,
    split: str,
    condition: str,
    labels: tuple[str, ...] | None = None,
) -> list[Photo]:
    rng = np.random.default_rng(seed)
    names = labels if labels is not None else (CLASSES if condition != "ood" else OOD_LABELS)
    photos: list[Photo] = []
    for label in names:
        for _ in range(per_class):
            photos.append(make_photo(rng, label, condition, split))
    rng.shuffle(photos)
    return photos


def stack_inputs(photos: list[Photo]) -> tuple[np.ndarray, np.ndarray]:
    """Return NCHW float64 inputs in 0..1 and integer class indexes for in-distribution photos."""
    from cropadv.features import to_chw

    images = np.stack([to_chw(photo.image) for photo in photos], axis=0)
    index = {name: i for i, name in enumerate(CLASSES)}
    targets = np.array([index[photo.label] for photo in photos], dtype=np.int64)
    return images, targets


def heavy_blur(image: np.ndarray, times: int = 4) -> np.ndarray:
    out = image.astype(np.float64)
    for _ in range(times):
        out = _box_blur(out)
    return np.clip(out, 0, 255).astype(np.uint8)


def _paint_crop(rng: np.random.Generator, label: str, condition: str) -> tuple[np.ndarray, tuple[str, ...]]:
    degradations: list[str] = []
    if condition == "lab":
        image = _canvas(rng, (22, 26, 20), 1.5)
        cy, cx = 48.0, 48.0
    else:
        image = _canvas(rng, (96, 76, 50), 8.0)
        cy = float(rng.uniform(42, 54))
        cx = float(rng.uniform(42, 54))
        degradations.append("sun_cast")

    if label == "berry_disease":
        _paint_berries(image, rng, cy, cx)
    else:
        leaf = _ellipse(cy, cx, 36, 26)
        green = np.array([36.0, 112.0, 46.0])
        if condition == "field":
            green = green + rng.normal(0, 5, 3)
        image[leaf] = green
        _veins(image, leaf, cx)
        _paint_on_leaf(image, rng, label, leaf, cy, cx)

    if condition == "field":
        image, extra = _degrade_field(image, rng)
        degradations.extend(extra)
    return image, tuple(degradations)


def _paint_ood(rng: np.random.Generator, label: str) -> tuple[np.ndarray, tuple[str, ...]]:
    if label == "soil":
        image = _canvas(rng, (108, 84, 54), 12.0)
        for _ in range(6):
            disk = _disk(float(rng.uniform(10, 86)), float(rng.uniform(10, 86)), float(rng.uniform(4, 10)))
            image[disk] = np.array([88.0, 70.0, 46.0])
        return image, ("soil",)
    if label == "shadow":
        return _canvas(rng, (16, 18, 14), 2.0), ("shadow", "underexposed")
    if label == "sky":
        image = _canvas(rng, (156, 196, 224), 3.0)
        return image, ("sky",)
    if label == "weed_patchy":
        image = _canvas(rng, (102, 80, 52), 8.0)
        _scatter_blades(image, rng, count=12, long=False)
        return image, ("weed",)
    if label == "grass_mat":
        image = _canvas(rng, (78, 150, 48), 10.0)
        _scatter_blades(image, rng, count=50, long=True)
        return image, ("grass",)
    if label == "unseen_magenta":
        image, _ = _paint_crop(rng, "healthy", "lab")
        leaf = _ellipse(48, 48, 36, 26)
        for _ in range(16):
            disk = _disk(float(rng.uniform(30, 66)), float(rng.uniform(34, 62)), float(rng.uniform(3, 6)))
            image[disk & leaf] = np.array([190.0, 36.0, 168.0])
        return image, ("unseen",)
    raise ValueError(label)


def _paint_on_leaf(
    image: np.ndarray,
    rng: np.random.Generator,
    label: str,
    leaf: np.ndarray,
    cy: float,
    cx: float,
) -> None:
    if label == "healthy":
        return
    if label == "leaf_rust":
        for _ in range(int(rng.integers(14, 24))):
            disk = _disk(float(rng.uniform(cy - 22, cy + 22)), float(rng.uniform(cx - 14, cx + 14)), float(rng.uniform(2, 3.4)))
            image[disk & leaf] = np.array([214.0, 118.0, 28.0])
        return
    if label == "brown_eye_spot":
        for _ in range(int(rng.integers(5, 9))):
            y = float(rng.uniform(cy - 18, cy + 18))
            x = float(rng.uniform(cx - 12, cx + 12))
            outer = _disk(y, x, 6.5)
            inner = _disk(y, x, 2.2)
            image[outer & leaf] = np.array([128.0, 74.0, 34.0])
            image[inner & leaf] = np.array([176.0, 170.0, 156.0])
        return
    if label == "leaf_miner":
        y, x = cy, cx - 6
        for _ in range(90):
            y = float(np.clip(y + rng.uniform(-2.4, 2.4), 10, 86))
            x = float(np.clip(x + rng.uniform(-2.4, 2.4), 10, 86))
            trail = _disk(y, x, 1.35)
            image[trail & leaf] = np.array([206.0, 194.0, 126.0])
        return
    raise ValueError(label)


def _paint_berries(image: np.ndarray, rng: np.random.Generator, cy: float, cx: float) -> None:
    for k in range(9):
        ang = k * np.pi * 2 / 9 + rng.uniform(-0.1, 0.1)
        y = cy + np.sin(ang) * 15
        x = cx + np.cos(ang) * 15
        body = _disk(y, x, 9.0)
        image[body] = np.array([42.0, 118.0, 52.0]) + rng.normal(0, 3, 3)
        lesion = _disk(y + 2.0, x - 1.0, 3.6)
        image[lesion & body] = np.array([36.0, 24.0, 20.0])
        shine = _disk(y - 3.0, x - 3.0, 1.8)
        image[shine & body] = np.array([86.0, 160.0, 90.0])


def _scatter_blades(image: np.ndarray, rng: np.random.Generator, count: int, long: bool) -> None:
    for _ in range(count):
        y = float(rng.uniform(4, 92))
        x = float(rng.uniform(4, 92))
        ry = float(rng.uniform(8, 18 if long else 12))
        rx = float(rng.uniform(1.4, 3.2))
        blade = _ellipse(y, x, ry, rx)
        if rng.random() < 0.5:
            tone = np.array([64.0, 148.0, 42.0])
        else:
            tone = np.array([168.0, 164.0, 48.0])
        image[blade] = tone


def _degrade_field(image: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, list[str]]:
    extra: list[str] = ["warm_cast", "noise"]
    image = image * np.array([1.08, 1.00, 0.90])
    if rng.random() < 0.30:
        image[:16, :, :] = image[:16, :, :] * 0.35 + np.array([110.0, 82.0, 48.0]) * 0.65
        image[-12:, :, :] = image[-12:, :, :] * 0.35 + np.array([110.0, 82.0, 48.0]) * 0.65
        extra.append("clutter")
    if rng.random() < 0.16:
        image *= 0.40
        extra.append("underexposed")
    if rng.random() < 0.24:
        disk = _disk(float(rng.uniform(18, 78)), float(rng.uniform(18, 78)), float(rng.uniform(16, 24)))
        image[disk] = np.array([252.0, 250.0, 244.0])
        extra.append("glare")
    image = image + rng.normal(0, 4.0, image.shape)
    # Blur last, so a blurred frame stays blurred instead of being repainted sharp.
    roll = rng.random()
    if roll < 0.24:
        image = _box_blur(_box_blur(_box_blur(image)))
        extra.append("heavy_blur")
    elif roll < 0.48:
        image = _box_blur(image)
        extra.append("mild_blur")
    return image, extra


def _canvas(rng: np.random.Generator, color: tuple[float, float, float], noise: float) -> np.ndarray:
    image = np.zeros((SIZE, SIZE, 3), dtype=np.float64)
    image[:] = color
    if noise:
        image += rng.normal(0, noise, image.shape)
    return image


def _ellipse(cy: float, cx: float, ry: float, rx: float) -> np.ndarray:
    yy, xx = np.ogrid[0:SIZE, 0:SIZE]
    return ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1


def _disk(cy: float, cx: float, radius: float) -> np.ndarray:
    yy, xx = np.ogrid[0:SIZE, 0:SIZE]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= radius ** 2


def _veins(image: np.ndarray, leaf: np.ndarray, cx: float) -> None:
    yy, xx = np.ogrid[0:SIZE, 0:SIZE]
    mid = leaf & (np.abs(xx - cx) <= 1.1)
    image[mid] *= 0.82


def _box_blur(image: np.ndarray) -> np.ndarray:
    padded = np.pad(image, ((1, 1), (1, 1), (0, 0)), mode="edge")
    return (
        padded[:-2, :-2]
        + padded[:-2, 1:-1]
        + padded[:-2, 2:]
        + padded[1:-1, :-2]
        + padded[1:-1, 1:-1]
        + padded[1:-1, 2:]
        + padded[2:, :-2]
        + padded[2:, 1:-1]
        + padded[2:, 2:]
    ) / 9.0
