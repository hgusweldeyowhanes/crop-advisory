# Buna Guard

Offline coffee disease scanner for a phone. A small int8 vision model runs in the browser, refuses bad or unfamiliar photos, and opens a bilingual treatment card from a local extension manual. Nothing is sent until the user asks to queue an uncertain case.

| | |
| --- | --- |
| **Crop** | Arabica coffee |
| **Phone classes** | Healthy, leaf miner, leaf rust, phoma, brown eye spot (trained on BRACOL) |
| **Stack** | NumPy, Pillow, FastAPI, a static PWA (no app store, no server model) |

## What is implemented

1. **On-device scan.** A 64×64 frame is pooled to an 8×8 RGB grid, with a few color-mark fractions, and classified by an int8 linear head. The phone page uses the same arithmetic as the Python scorer. The weights come from the BRACOL photos, not from the synthetic study.
2. **Gates before any spray card.** Blur, light, glare, contrast, and framing are checked first. Low confidence, a thin margin, or distance from the class prototypes sends the case to review instead of a treatment. The thresholds are fit on the real training leaves.
3. **Bilingual cards.** English and Amharic steps for organic care and registered chemical options live in one JSON file. The guide box ranks them with BM25, including a light Amharic suffix trim. The phone keeps that file in IndexedDB's companion cache.
4. **Offline queue.** Uncertain scans stay in IndexedDB. When the phone is online, "Send to agronomist" posts them to a SQLite inbox.
5. **Held-out study.** Lab-only training versus the same model with gates, plus a field-augmentation arm, int8 and int4, a hard-field JSONL split, and a phone timing button.

The study photos are synthetic. They stand in for a PlantVillage-versus-field comparison. The phone scanner is a separate model, trained on the BRACOL leaf photos. Put the zip at `data/BRACOL_coffee_leaf_ images_datasets.zip`. Git ignores that zip and `data/raw/`. Coffee berry disease stays in the guide only, because that set does not contain berries, and the scanner asks for one leaf. Retrain the phone model with `python -m cropadv.cli bracol`.

## Measured result

Same lab-trained weights. The test seed was not used to set thresholds. Full table: `results/STUDY.md`.

| System | False-positive treatment rate | OOD rejection | Lab top-1 | Field top-1 | Field drop |
| --- | --- | --- | --- | --- | --- |
| Lab, no gate | 0.843 | 0.000 | 0.978 | 0.317 | 0.661 |
| Lab, gated | 0.000 | 1.000 | 0.978 | 0.317 | 0.661 |

False-positive treatment rate is the share of photos that receive a disease card for the wrong problem. Out-of-distribution photos are soil, shadow, sky, weeds, a grass mat, and an unseen magenta spot. Gating drives that rate from 0.843 to 0.000 and rejects every out-of-distribution photo in the split. It does this by refusing most field frames: coverage on all field photos is 0.089, and on field photos without blur, glare, or underexposure it is 0.186. Selective accuracy on the cards it does show is 1.000.

Field augmentation raises ungated field top-1 from 0.317 to 0.583 and lowers lab top-1 from 0.978 to 0.717. That study compared the lab int8 model with the augmented one. Int8 does not change selective accuracy. Int4 drops it by 0.071. The study int8 file is 260 bytes, under the 15 MB budget. The phone page uses the BRACOL color-grid model in `web/model/model.json`, not that study file.

On the BRACOL validation split, that phone model reached top-1 0.608 after int8. It advised on 0.899 of those leaves, and 0.622 of the advised cards matched the label. Full counts are in `results/bracol.json`. Training recorded a prototype limit of 52.14. The checked-in phone model uses 100.

## Quick start

```bash
cd crop-advisory
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -e ".[dev]"
```

```bash
pytest -q
python -m cropadv.cli serve
# http://127.0.0.1:8090/
```

`eval` is only needed to reproduce the synthetic study. The phone model is already in `web/model/model.json`.

`eval` retrains the synthetic study and rewrites `results/summary.json`, `results/STUDY.md`, and `data/splits/hard_field.jsonl`. It leaves `web/model/model.json` in place when that file is the BRACOL phone model. The checked-in study files are from seed `2028` for the test split. `web/model/model.json` is the file the phone loads. `results/bracol.json` is the training summary from that phone model.

## Project layout

```text
src/cropadv/
  images.py        lab, field, and out-of-distribution photo generator
  features.py      blur, light, framing, and symptom measures
  net.py           4x4 spatial pool, int8 / int4 head, conv gradient check
  gates.py         retake, review, or advise
  rag.py           card lookup and BM25
  queue_store.py   SQLite inbox
  study.py         train, calibrate, score, export the synthetic study
  leafnet.py       train and score the BRACOL phone model
  bracol.py        read the local BRACOL zip
  api.py           phone app plus /v1/cases
web/               PWA: scan, guide, queue, study
data/splits/       hard-field manifest
results/           metrics and study notes
```

## Phone flow

1. Open the page once while online so the service worker can cache the app, the model, and the manuals.
2. Photograph one coffee leaf, or tap a sample chip. Berry disease is in the guide only.
3. A bad frame asks for a retake. An unfamiliar frame is stored on the phone and is not given a spray card.
4. A confident match shows organic steps and chemical cautions in English or Amharic.
5. From Queue, send held cases when a signal is back, or delete a case that should not be sent. Sent cases land in the local inbox at `GET /v1/cases`.

Cards name registered-product practice and the label rate. They do not invent a dose.

## Research question

How much does confidence-threshold gating combined with domain-specific image quality filtering reduce false-positive treatment recommendations on noisy field photos, compared with a standard lab-trained classifier?

Reproduce with `python -m cropadv.cli eval`. Thresholds come from lab photos plus unlabeled field frames. The test split is held out. GitHub Actions runs `pytest -q` and checks `GET /v1/health` on each push and pull request.
