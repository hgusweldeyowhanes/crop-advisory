# Buna Guard study notes

How much does confidence-threshold gating combined with domain-specific image quality filtering reduce false-positive treatment recommendations on noisy field photos, compared with a standard lab-trained classifier?

Numbers below come from `python -m cropadv.study`. The test split is seeded and was not used to set thresholds.

## Primary contrast

Both rows use the lab-trained network. The gated row adds blur, light, framing, confidence, prototype distance, and symptom checks.

| System | False-positive treatment rate | OOD rejection | Lab top-1 | Field top-1 | Field drop |
| --- | --- | --- | --- | --- | --- |
| Lab, no gate | 0.843 | 0.000 | 0.978 | 0.317 | 0.661 |
| Lab, gated | 0.000 | 1.000 | 0.978 | 0.317 | 0.661 |

False-positive treatment rate change: +0.843 (positive means fewer bad spray cards).

## Synthetic study model

These numbers are the lab-trained int8 network used in the study. The phone page loads the separate BRACOL color-grid model. Field-augmented training is reported above as `aug_*`.

- False-positive treatment rate: 0.000
- OOD rejection: 1.000
- Field coverage (share that receive a card): 0.089
- Selective accuracy on those cards: 1.0
- Coverage on field photos without blur, glare, or underexposure: 0.186
- Selective accuracy on that usable slice: 1.000
- Int8 selective-accuracy drop versus float: 0.0
- Int4 selective-accuracy drop versus float: 0.0714

Training with field augmentations changes the ungated field top-1 from 0.317 to 0.583, and the lab top-1 from 0.978 to 0.717.

## Footprint

- Parameters: 245
- Float32 weights: 1960 bytes
- Int8 weights: 260 bytes
- Int4 weights: 140 bytes
- Python forward pass: 0.014 ms per image
- Under the 15 MB budget: True

The hard-field manifest is `data/splits/hard_field.jsonl`. Example frames are in `data/hard_field/`.

These photos are synthetic. They are a reproducible stand-in for a PlantVillage-versus-field study, not a substitute for a labeled set of real farm photographs.
