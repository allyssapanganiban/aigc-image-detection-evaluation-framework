# Gemini image edits (news photos)

Public-facing batch script for the **news-images v2** edit pipeline described in **`Final_Semester_Report.pdf`** (Week 8: *News Images v2 Dataset Curation + API-Based Image Editing*).

## What this folder contains

| File | Role |
|------|------|
| `README.md` | Setup, environment variables, CSV schema, resume behavior |
| `run_gemini_edits.py` | Calls Gemini image-capable API; writes edited PNGs and append-only CSV logs |

## Goal

Same as OpenAI pipeline: **photorealistic enhancement** of real news photos using headline context, without changing scene content or adding text. Pairs feed the **edited vs original** analysis in **`Final_Semester_Report.pdf`** (Week 9).

## Dataset (not in this repository)

- **Inputs:** directory of originals + `metadata_images.csv` (`filename`, `title`).
- **Default paths** match the report’s storage layout; override with environment variables when replicating elsewhere.

## Environment variables

**Required**

| Variable | Purpose |
|----------|---------|
| `GEMINI_API_KEY` | Google Gemini / GenAI API key |

**Optional (paths)**

| Variable | Default (example institutional path) |
|----------|--------------------------------------|
| `NEWS_IMAGES_DIR` | `/large-storage/AIGC/news-images-v2/images` |
| `NEWS_METADATA_CSV` | `/large-storage/AIGC/news-images-v2/metadata_images.csv` |
| `GEMINI_EDITS_OUT_DIR` | `/large-storage/AIGC/news-images-v2-run/edits_gemini` |

## How to run

```bash
cd scripts/gemini_image_edits
source ../../.venv/bin/activate   # from project root venv
pip install -r ../../requirements.txt
export GEMINI_API_KEY="..."
python run_gemini_edits.py
```

Optional loop:

```bash
while true; do python run_gemini_edits.py; sleep 10; done
```

## Outputs (written to `GEMINI_EDITS_OUT_DIR`)

- **Edited images:** `{original_stem}_gemini.png`
- **`pairs_gemini_success.csv`:** `real_filename`, `ai_filename`, `title`, `source` (`gemini`)
- **`pairs_gemini_fail.csv`:** same plus `error_type`, `error_msg`

## Batching and resume

- Up to **`BATCH_SIZE`** (500) new attempts per run, shuffled with **`SEED`**, excluding rows already in success/fail CSVs or with an existing output PNG.
- **`SLEEP_BETWEEN`:** 0.6 s between successes.
- Quota / 429: logs to fail CSV, sleeps (retry delay parsed when present).

## Model (in code)

- **`MODEL`:** `gemini-3.1-flash-image-preview`
- **Response:** image modality only (`response_modalities=["IMAGE"]`).

Details and evaluation context: **`Final_Semester_Report.pdf`**.
