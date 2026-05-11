# 03 — Low-level features (AIDE-style)

## Report reference

**`Final_Semester_Report.pdf`** — **Week 2** (*Low-Level Feature Signals Used in AIDE*): DCT patch statistics, SRM residuals, per-model histograms, Cohen’s d rankings, and interpretation for Self-Synthesis vs. UniversalFakeDetect.

## Goal

Quantify separability of **real vs. fake** using low-level statistics aligned with the **AIDE** reference implementation (DCT reconstruction module + SRM filter bank).

## Datasets

Same benchmarks as Week 1–2 in the PDF: **Self-Synthesis (GAN)** and **UniversalFakeDetect (DM)**. Requires a local checkout of the **AIDE** repository; paths in code must match your layout.

## Files in this folder

| File | Description |
|------|-------------|
| **`README.md`** | This page. |
| **`from_code_compilation.py`** | Lines 658–1750 of `notebooks/from_code_compilation_COMPLETE.py` (see **`CODE_COMPILATION_SPLIT_MANIFEST.md`**). |

## How to run

1. Install dependencies from **`requirements.txt`**.  
2. Configure **AIDE** path and dataset roots in **`from_code_compilation_COMPLETE.py`** (or this slice inside a notebook session).  
3. Run cells **after** the cells in slice **02** (or run the full export from the top).

**Slice dependency:** assumes variables and imports from **slice 02** and earlier cells in the full notebook export.
