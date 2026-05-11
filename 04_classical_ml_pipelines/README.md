# 04 — Classical ML on engineered features

## Report reference

**`Final_Semester_Report.pdf`** — **Week 3** (*Low-Level AIDE Features: SVM + PCA + CNN Pipeline* — SVM / PCA / LOMO sections): metrics tables, random vs. leave-one-model-out behavior, and discussion.

## Goal

Train **SVM** classifiers (with and without **PCA**) on the scalar AIDE-style feature vectors; evaluate **random 75/25 splits** and **leave-one-model-out (LOMO)** generalization.

## Datasets

Feature matrices built from **Self-Synthesis** and **UniversalFakeDetect** (see Week 2–3 in **`Final_Semester_Report.pdf`**).

## Files in this folder

| File | Description |
|------|-------------|
| **`README.md`** | This page. |
| **`from_code_compilation.py`** | Lines 1751–2380 of the full export (SVM utilities and runs; stops before the ResNet18 image pipeline section). |

## How to run

Execute within the same session as slices **02–03**, or run **`notebooks/from_code_compilation_COMPLETE.py`** from the beginning through this region so `df_aide1` / `df_aide2` (and related objects) exist.

Optional future entry point (not required for grading): `python -m src.models.classical ...` once refactored.

**Slice dependency:** requires outputs from **03** and earlier.
