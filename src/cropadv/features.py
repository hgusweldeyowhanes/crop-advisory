"""Pixel features shared by the quality gate and the phone page.

The phone port in web/infer.js follows these formulas. Keep them in lockstep.
Values are plain floats so a browser and CPython agree on the same RGB bytes.
"""

from __future__ import annotations

import numpy as np

from cropadv.constants import INPUT_SIZE, SOURCE_SIZE


def to_chw(image: np.ndarray) -> np.ndarray:
    """Box-pool a 96x96 RGB image to a 32x32 CHW tensor in 0..1."""
    if image.shape[0] != SOURCE_SIZE or image.shape[1] != SOURCE_SIZE or image.shape[2] != 3:
        raise ValueError(f"expected {(SOURCE_SIZE, SOURCE_SIZE, 3)}, got {image.shape}")
    factor = SOURCE_SIZE // INPUT_SIZE
    pooled = image.reshape(INPUT_SIZE, factor, INPUT_SIZE, factor, 3).mean(axis=(1, 3))
    chw = np.transpose(pooled, (2, 0, 1)).astype(np.float64)
    return chw / 255.0


def quality_features(image: np.ndarray) -> dict[str, float]:
    """Hand measures used only for gating, not as CNN inputs."""
    red = image[:, :, 0].astype(np.float64)
    green = image[:, :, 1].astype(np.float64)
    blue = image[:, :, 2].astype(np.float64)
    luma = (red * 299 + green * 587 + blue * 114) / 1000.0
    center = luma[1:-1, 1:-1]
    lap = luma[:-2, 1:-1] + luma[2:, 1:-1] + luma[1:-1, :-2] + luma[1:-1, 2:] - 4.0 * center
    height, width = luma.shape
    y0, y1 = int(height * 0.30), int(height * 0.70)
    x0, x1 = int(width * 0.30), int(width * 0.70)
    plant = _plant_mask(red, green, blue)
    center_plant = plant[y0:y1, x0:x1]
    border = np.ones(plant.shape, dtype=bool)
    border[y0:y1, x0:x1] = False
    return {
        "blur": float(np.mean(lap * lap)),
        "luma": float(luma.mean()),
        "contrast": float(luma.std()),
        "glare": float(np.mean(luma >= 235.0)),
        "dark": float(np.mean(luma <= 28.0)),
        "center_plant": float(center_plant.mean()),
        "border_plant": float(plant[border].mean()),
        "rust_frac": float(_rust_mask(red, green, blue).mean()),
        "brown_frac": float(_brown_mask(red, green, blue).mean()),
        "pale_frac": float(_pale_mask(red, green, blue).mean()),
        # Center only, so a dark studio background is not counted as a berry lesion.
        "lesion_frac": float(_lesion_mask(red, green, blue)[y0:y1, x0:x1].mean()),
    }


def _plant_mask(red: np.ndarray, green: np.ndarray, blue: np.ndarray) -> np.ndarray:
    leafy = (green > red + 10) & (green > blue + 8) & (green > 50)
    fruit = (red > 140) & (red > green + 30) & (red > blue + 40) & (blue < 140)
    return leafy | fruit


def _rust_mask(red: np.ndarray, green: np.ndarray, blue: np.ndarray) -> np.ndarray:
    return (red > 160) & (green > 70) & (green < 190) & (blue < 100) & (red > green + 40) & (red > blue + 70)


def _brown_mask(red: np.ndarray, green: np.ndarray, blue: np.ndarray) -> np.ndarray:
    return (red > 90) & (red < 175) & (green > 45) & (green < 120) & (blue < 90) & (red > green + 20) & (green > blue + 10)


def _pale_mask(red: np.ndarray, green: np.ndarray, blue: np.ndarray) -> np.ndarray:
    return (red > 175) & (green > 160) & (blue > 90) & (blue < 180) & (np.abs(red - green) < 40) & (green > blue + 25)


def _lesion_mask(red: np.ndarray, green: np.ndarray, blue: np.ndarray) -> np.ndarray:
    """Dark sunken marks that touch green tissue, not a dark backdrop."""
    dark = (red < 55) & (green < 42) & (blue < 40)
    leafy = (green > red + 10) & (green > blue + 8) & (green > 50)
    padded = np.pad(leafy, 1, mode="constant", constant_values=False)
    neighbor = (
        padded[:-2, :-2]
        | padded[:-2, 1:-1]
        | padded[:-2, 2:]
        | padded[1:-1, :-2]
        | padded[1:-1, 2:]
        | padded[2:, :-2]
        | padded[2:, 1:-1]
        | padded[2:, 2:]
    )
    return dark & neighbor
