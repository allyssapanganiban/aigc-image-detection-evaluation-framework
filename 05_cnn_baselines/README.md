# 05 — CNN baselines (ResNet18)

## Report reference

**`Final_Semester_Report.pdf`** — **Week 3** (ResNet18 fine-tuning + LOMO) and the **ResNet18** portions of **Week 4** where applicable.

## Goal

Fine-tune **ResNet18** for binary real vs. fake classification on image pixels; compare random split vs. **LOMO** to assess cross-generator behavior.

## Datasets

**Self-Synthesis** and **UniversalFakeDetect** image manifests (`df_paths1`, `df_paths2` in the export).

## Files in this folder

| File | Description |
|------|-------------|
| **`README.md`** | This page. |
| **`from_code_compilation.py`** | Lines 2381–2583: `ImageDFDataset`, training loop, ResNet18 runs (see manifest). |

## How to run

GPU recommended. Run after slices **02–04** in one session, or use the full **`from_code_compilation_COMPLETE.py`** from the top.

**Slice dependency:** requires path tables and environment from earlier cells.
