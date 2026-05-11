# AIGC image detection and evaluation (code + final report)

Materials for a semester research project on **detecting AI-generated and AI-edited images**: benchmark-style experiments, CNN baselines, low-level (AIDE-style) features, embeddings, and a **news-photo edit** threat model.

Anyone browsing this repository on GitHub should start with **`Final_Semester_Report.pdf`** at the root: it contains **all figures, tables, and narrative results**. This repository holds **source code** and that single PDF only (no datasets or image banks in git).

---

## Primary document (results)

| File | Contents |
|------|----------|
| **`Final_Semester_Report.pdf`** | Full write-up: motivation, related work, methods, weekly deliverables, plots, and interpretation |

---

## Code layout

| Path | Description |
|------|-------------|
| **`notebooks/from_code_compilation_COMPLETE.py`** | One-file export of the semester Jupyter work. Intended to be executed **top-to-bottom** in an IDE or split back into notebooks after paths are configured for your machine. |
| **`01_…`–`09_…/`** | Each folder has a **`README.md`** (goal, datasets, how to run, link to the PDF) and, where applicable, **`from_code_compilation.py`** — a **verbatim slice** of the full export for that research thread. |
| **`CODE_COMPILATION_SPLIT_MANIFEST.md`** | Maps each slice to line ranges in `from_code_compilation_COMPLETE.py`. |
| **`src/`** | Small reusable helpers (metrics, seeds, I/O stubs); safe to extend when refactoring the export. |
| **`scripts/openai_image_edits/run_openai_edits.py`** | Batch OpenAI **image edit** calls for news v2 (see script folder README). |
| **`scripts/gemini_image_edits/run_gemini_edits.py`** | Batch Gemini image edits for news v2 (see script folder README). |
| **`requirements.txt`** | Python dependencies (3.9+). |
| **`Makefile`** | Optional: `make venv`, `make install`, `make freeze` (writes `outputs/pip-freeze.txt` locally; that folder is gitignored). |

---

## Slice files (`from_code_compilation.py`)

Slices are **not** independent programs: **later slices assume imports, paths, and in-memory variables from earlier slices** in `from_code_compilation_COMPLETE.py`. They are provided so reviewers can open the code next to the matching **week / section** described in **`Final_Semester_Report.pdf`**. See each task **`README.md`** and **`CODE_COMPILATION_SPLIT_MANIFEST.md`**.

---

## Quickstart (Python 3.9+)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Configure **local dataset paths** inside `from_code_compilation_COMPLETE.py` (or refactor into `src/`) before re-executing experiments. API edit pipelines require **`OPENAI_API_KEY`** / **`GEMINI_API_KEY`** (see `scripts/*/README.md`).

---

## For instructors / reviewers

1. Read **`Final_Semester_Report.pdf`** for claims, plots, and dataset names.  
2. Use **`notebooks/from_code_compilation_COMPLETE.py`** (or per-task **`from_code_compilation.py`** slices) to inspect implementation details.  
3. Use **`scripts/openai_image_edits/`** and **`scripts/gemini_image_edits/`** for the news-image **generation** procedure referenced in the report’s Week 8 section.
