# 06 — ResNet18/50, embeddings, t-SNE, and UMAP

## Report reference

**`Final_Semester_Report.pdf`** — **Week 4** (*ResNet18 vs. ResNet50 Fine-Tuning + t-SNE*) and **Week 5** (*UMAP Aggregated Visualizations*): accuracy/AUC summaries, before/after embedding plots, and discussion of separation vs. overfitting.

## Goal

Compare **ResNet18** and **ResNet50** under random and LOMO evaluation; extract **penultimate embeddings**; visualize with **t-SNE** and **UMAP** (aggregated before/after fine-tuning).

## Datasets

Same benchmark manifests as Weeks 3–4 in the PDF.

## Files in this folder

| File | Description |
|------|-------------|
| **`README.md`** | This page. |
| **`from_code_compilation.py`** | Lines 2584–3106: ResNet50 training blocks, embedding extraction, t-SNE and UMAP drivers (see manifest). |

## How to run

Run in a session where **`df_paths1`**, **`df_paths2`**, and prior imports exist, or execute the full export from the start. Ensure `torch`, `torchvision`, `umap-learn` are installed (`requirements.txt`).

**Slice dependency:** relies on trained models and helpers from **05** and earlier slices.
