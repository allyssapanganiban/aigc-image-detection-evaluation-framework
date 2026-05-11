# 02 — Dataset survey and exploratory setup

## Report reference

**`Final_Semester_Report.pdf`** — **Week 1** (dataset inventory, sample images) and the start of **Week 2** (path handling for benchmark trees used in later feature work).

## Goal

Document and load **benchmark** real vs. AI image collections in a consistent folder layout (`model/0_real`, `model/1_fake`) for downstream feature and model experiments.

## Datasets (see PDF for full names and rationale)

| Dataset | Role in project |
|---------|-----------------|
| **Self-Synthesis (GAN-based)** | Nine GAN families; used in Weeks 2–4 for low-level features, SVM, and CNN baselines. |
| **UniversalFakeDetect (diffusion-based)** | Eight diffusion-related generators; same pipeline as above for comparison. |

Paths inside `from_code_compilation.py` point to local research storage; **edit them** before re-running on another machine.

## Files in this folder

| File | Description |
|------|-------------|
| **`README.md`** | This page. |
| **`from_code_compilation.py`** | Lines 1–657 of `notebooks/from_code_compilation_COMPLETE.py`: exploratory loading and Dataset 1–oriented setup (see manifest). |

## How to run

1. Obtain the datasets described in **`Final_Semester_Report.pdf`**.  
2. Open **`from_code_compilation.py`** or the same region in **`notebooks/from_code_compilation_COMPLETE.py`**.  
3. Update **`DATA_ROOT`** / equivalent paths.  
4. Execute cells in order inside a Jupyter session or compatible IDE.

**Slice dependency:** this file is the **first** slice; later slices build on symbols defined here and in the full export.
