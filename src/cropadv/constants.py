"""Shared labels, seeds, and image sizes.

The phone page and the Python study both assume these class names and sizes.
"""

from __future__ import annotations

CLASSES = (
    "healthy",
    "leaf_rust",
    "berry_disease",
    "brown_eye_spot",
    "leaf_miner",
)

# Photos that are not a scouting shot of one of the classes above.
OOD_LABELS = (
    "soil",
    "shadow",
    "sky",
    "weed_patchy",
    "grass_mat",
    "unseen_magenta",
)

DISEASE_LABELS = tuple(label for label in CLASSES if label != "healthy")

SOURCE_SIZE = 96
INPUT_SIZE = 32
POOL = SOURCE_SIZE // INPUT_SIZE  # exact 3x3 box pool

TRAIN_SEED = 2026
CAL_SEED = 2027
TEST_SEED = 2028

# Framing rules for a close-up of one leaf or one berry cluster.
# They are protocol constants, not fit on the test split.
CENTER_PLANT_MIN = 0.45
BORDER_PLANT_MAX = 0.70

# Symptom floors. A disease card is withheld when the photo lacks that symptom.
# Floors sit under the painted lab lesions and above a clean leaf.
SYMPTOM_MIN = {
    "leaf_rust": ("rust_frac", 0.012),
    "brown_eye_spot": ("brown_frac", 0.015),
    "leaf_miner": ("pale_frac", 0.008),
    "berry_disease": ("lesion_frac", 0.018),
}

CONF_MIN = 0.60
MARGIN_MIN = 0.12

REASONS = {
    "blur": "The photo is blurry.",
    "dark": "There is not enough light.",
    "bright": "The photo is washed out.",
    "glare": "Sun glare covers the leaf.",
    "low_contrast": "The photo has too little contrast.",
    "no_leaf": "No coffee leaf or berry cluster is in the frame.",
    "not_single_leaf": "Frame one leaf or one berry cluster, not a whole thicket.",
    "low_confidence": "The model is not sure.",
    "low_margin": "Two problems look equally likely.",
    "ood": "This photo does not match a known coffee problem.",
    "symptom": "The visible marks do not match the predicted problem.",
}
