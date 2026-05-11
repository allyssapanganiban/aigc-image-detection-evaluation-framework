# 08 — News image edit dataset generation

## Report reference

**`Final_Semester_Report.pdf`** — **Week 7** (*Media News Article Dataset Feasibility*) and **Week 8** (*News Images v2 Dataset Curation + API-Based Image Editing*): source layout (`images/`, `metadata_images.csv`), OpenAI vs. Gemini pipelines, batching, resume logic, and output counts.

## Goal

Produce **paired** {original news photo, AI-enhanced photo} using controlled prompts (headline as context only) for realistic **photo editing**, not scene resynthesis.

## Datasets

- **News images v2:** real photos + `metadata_images.csv` (`filename`, `title`) on local or shared storage (paths in **`scripts/*/run_*.py`** and in the PDF).  
- Optional exploratory **news v1** triplet pairing appears in the **`from_code_compilation.py`** slice for this folder (see PDF / Week 8 context).

## Files in this folder

| File | Description |
|------|-------------|
| **`README.md`** | This page. |
| **`from_code_compilation.py`** | Lines 4246–4794: pairing / prep code from the export (see manifest). |

## Production scripts (recommended for replication)

| Location | Role |
|----------|------|
| **`scripts/openai_image_edits/run_openai_edits.py`** | OpenAI **Images Edit** batch job |
| **`scripts/gemini_image_edits/run_gemini_edits.py`** | Gemini image batch job |
| Each script’s **`README.md`** | Environment variables, CSV schema, resume semantics |

## How to run

1. Read **`Final_Semester_Report.pdf`** Week 8 for methodology.  
2. Configure **`NEWS_IMAGES_DIR`**, **`NEWS_METADATA_CSV`**, **`OPENAI_EDITS_OUT_DIR`** / **`GEMINI_EDITS_OUT_DIR`** (see script READMEs).  
3. `export OPENAI_API_KEY=...` or `export GEMINI_API_KEY=...`, then `python run_openai_edits.py` / `python run_gemini_edits.py`.

**Slice dependency:** the `from_code_compilation.py` excerpt assumes symbols from earlier weeks if executed as a script; prefer the standalone **`scripts/`** runners for dataset generation.
