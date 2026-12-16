"""Read the local BRACOL zip.

The file the operator downloaded has local file headers and deflate
payloads, and it has no central directory, so zipfile cannot open it.
Stress code 5 is a mix of symptoms, so those photos are left out of
the single-label scan classes.
"""

from __future__ import annotations

import io
import struct
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

SCAN_CLASSES = ("healthy", "leaf_miner", "leaf_rust", "phoma", "brown_eye_spot")
STRESS_TO_LABEL = {
    0: "healthy",
    1: "leaf_miner",
    2: "leaf_rust",
    3: "phoma",
    4: "brown_eye_spot",
}


def default_zip(root: Path | None = None) -> Path:
    base = root or Path(__file__).resolve().parents[2]
    return base / "data" / "BRACOL_coffee_leaf_ images_datasets.zip"


def _walk(raw: bytes) -> tuple[dict[int, bytes], str]:
    """Return jpeg bytes by numeric id, plus the dataset CSV text."""
    pos = 0
    size = len(raw)
    images: dict[int, bytes] = {}
    csv_text = ""
    while pos + 30 <= size and raw[pos : pos + 4] == b"PK\x03\x04":
        method = struct.unpack_from("<H", raw, pos + 8)[0]
        comp = struct.unpack_from("<I", raw, pos + 18)[0]
        name_len, extra_len = struct.unpack_from("<HH", raw, pos + 26)
        name = raw[pos + 30 : pos + 30 + name_len].decode("utf-8", "replace")
        start = pos + 30 + name_len + extra_len
        blob = raw[start : start + comp]
        pos = start + comp
        if method == 0:
            payload = blob
        elif method == 8:
            try:
                payload = zlib.decompress(blob, -15)
            except zlib.error:
                continue
        else:
            continue
        lower = name.lower()
        if lower.endswith("dataset.csv"):
            csv_text = payload.decode("utf-8", "replace")
        elif lower.endswith(".jpg"):
            stem = Path(name).stem
            if stem.isdigit():
                images[int(stem)] = payload
    if not csv_text or not images:
        raise ValueError("BRACOL zip has no readable images or dataset.csv")
    return images, csv_text


def _labels(csv_text: str) -> dict[int, str]:
    labels: dict[int, str] = {}
    for line in csv_text.splitlines()[1:]:
        if not line.strip():
            continue
        parts = line.split(",")
        image_id = int(parts[0])
        stress = int(parts[1])
        label = STRESS_TO_LABEL.get(stress)
        if label is not None:
            labels[image_id] = label
    return labels


def load_arrays(zip_path: Path, size: int = 64) -> tuple[np.ndarray, np.ndarray, list[int], dict[int, bytes]]:
    """Decode labeled leaves to uint8 squares. Mixed stress code 5 is skipped.

    The last value maps an image id to the original JPEG bytes, so sample
    chips can be saved without reading the zip again.
    """
    images, csv_text = _walk(zip_path.read_bytes())
    labels = _labels(csv_text)
    pixels: list[np.ndarray] = []
    targets: list[int] = []
    ids: list[int] = []
    class_index = {name: index for index, name in enumerate(SCAN_CLASSES)}
    for image_id in sorted(images):
        label = labels.get(image_id)
        if label is None:
            continue
        try:
            with Image.open(io.BytesIO(images[image_id])) as photo:
                photo = photo.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
                frame = np.asarray(photo, dtype=np.uint8)
        except (OSError, ValueError):
            continue
        if frame.shape != (size, size, 3):
            continue
        pixels.append(frame)
        targets.append(class_index[label])
        ids.append(image_id)
    if not pixels:
        raise ValueError("no labeled BRACOL photos could be decoded")
    return np.stack(pixels), np.array(targets, dtype=np.int64), ids, images


def save_preview(payload: bytes, dest: Path, size: int = 480) -> None:
    """Save one original leaf, resized, for the sample chips."""
    with Image.open(io.BytesIO(payload)) as photo:
        photo = photo.convert("RGB")
        photo.thumbnail((size, size), Image.Resampling.LANCZOS)
        dest.parent.mkdir(parents=True, exist_ok=True)
        photo.save(dest, format="PNG")
