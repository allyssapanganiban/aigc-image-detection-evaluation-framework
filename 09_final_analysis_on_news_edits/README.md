# 09 — Final analysis on news-image edits

## Report reference

**`Final_Semester_Report.pdf`** — **Week 9** (*News Image Edits — Representation Tests with ResNet50 vs. AIDE Low-Level Features*): paired OpenAI/Gemini edits, UMAP on embeddings and on low-level features, kNN accuracy, and takeaways.

## Goal

On **paired** {real, edited} news photos, compare **ResNet50 embedding space** vs. **AIDE-style scalar features** for separability of originals vs. enhancements.

## Datasets

Paired manifests and image directories produced in **Week 8** (OpenAI / Gemini outputs). Filenames and CSV column names are described in the PDF and in **`scripts/*/README.md`**.

## Files in this folder

| File | Description |
|------|-------------|
| **`README.md`** | This page. |
| **`from_code_compilation.py`** | Lines 4795–end of `notebooks/from_code_compilation_COMPLETE.py` (see manifest). |

## How to run

1. Reconstruct or obtain the paired dataset described in **`Final_Semester_Report.pdf`**.  
2. Update paths inside **`from_code_compilation_COMPLETE.py`** (Week 9 section) to your local layout.  
3. Execute after all prerequisite imports and models from earlier weeks are available, **or** run the **entire** `from_code_compilation_COMPLETE.py` from the top in one session.

**Slice dependency:** this is the **last** slice; it assumes variables from **02** through **08** in the monolithic export.
