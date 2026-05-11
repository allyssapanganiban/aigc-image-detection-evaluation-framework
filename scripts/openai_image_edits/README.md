# OpenAI image edits (news photos)

Public-facing batch script for the **news-images v2** edit pipeline described in **`Final_Semester_Report.pdf`** (Week 8: *News Images v2 Dataset Curation + API-Based Image Editing*).

## What this folder contains

| File | Role |
|------|------|
| `README.md` | Setup, environment variables, CSV schema, resume behavior |
| `run_openai_edits.py` | Calls OpenAI **Images Edit** API; writes edited PNGs and append-only CSV logs |

## Goal

Given real news images plus headline text from `metadata_images.csv`, generate **one photorealistic enhancement** per image (clarity / color only; no new objects, no scene change, no overlaid text). Outputs support downstream **original vs edited** detection experiments (see **`Final_Semester_Report.pdf`**, Week 9).

## Dataset (not in this repository)

- **Inputs:** directory of originals + `metadata_images.csv` with at least `filename`, `title` (headline for prompt context only).
- **Default paths** in the script match the report’s **Ocelot / large-storage** layout; override with environment variables on other machines.

## Environment variables

**Required**

| Variable | Purpose |
|----------|---------|
| `OPENAI_API_KEY` | OpenAI API authentication |

**Optional (paths)**

| Variable | Default (example institutional path) |
|----------|--------------------------------------|
| `NEWS_IMAGES_DIR` | `/large-storage/AIGC/news-images-v2/images` |
| `NEWS_METADATA_CSV` | `/large-storage/AIGC/news-images-v2/metadata_images.csv` |
| `OPENAI_EDITS_OUT_DIR` | `/large-storage/AIGC/news-images-v2-run/edits_openai` |

## How to run

```bash
cd scripts/openai_image_edits
python -m venv ../../.venv   # or use project root .venv
source ../../.venv/bin/activate
pip install -r ../../requirements.txt
export OPENAI_API_KEY="..."
# Optional: export NEWS_IMAGES_DIR=... NEWS_METADATA_CSV=... OPENAI_EDITS_OUT_DIR=...
python run_openai_edits.py
```

Continuous batching (optional):

```bash
while true; do python run_openai_edits.py; sleep 10; done
```

## Outputs (written to `OPENAI_EDITS_OUT_DIR`)

- **Edited images:** `{original_stem}_gpt.png`
- **`pairs_openai_success.csv`:** append-only success log  
  Columns: `real_filename`, `ai_filename`, `title`, `source` (`openai`)
- **`pairs_openai_fail.csv`:** append-only failures  
  Columns: `real_filename`, `ai_filename`, `title`, `source`, `error_type`, `error_msg`

## Batching and resume

- Each run processes up to **`BATCH_SIZE`** (500) rows shuffled with fixed **`SEED`** among rows not yet succeeded, failed-with-record, or skipped because output file already exists.
- If `{stem}_gpt.png` already exists, that row is skipped (safe to re-run after interruption).
- **`SLEEP_BETWEEN`** seconds (0.6) between successful requests to reduce rate-limit risk.
- Rate limits: script sleeps (parsed retry hint when available) and logs to the fail CSV.

## Model and API parameters (in code)

- **`MODEL`:** `gpt-image-1.5`
- **`SIZE`:** `auto` (see OpenAI docs for other allowed values)

For methodology and result counts, see **`Final_Semester_Report.pdf`**.
