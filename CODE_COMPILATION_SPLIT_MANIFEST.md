# Code Compilation.py split manifest

The semester export was split **without editing** into task folders as `from_code_compilation.py`.

**Canonical full export:** `notebooks/from_code_compilation_COMPLETE.py` (same text as the original `Code Compilation.py` export).

**Figures, tables, and interpretation:** repository root **`Final_Semester_Report.pdf`** (Week-by-week sections align with folders `01`–`09`; slices are code-only excerpts).

| Part | Lines (1-based, inclusive) | Folder |
|------|---------------------------|--------|
| 01 Literature / concept map | *(no executable cells in compilation)* | `01_literature_review_and_concept_map/` |
| 02 Dataset survey | 1–657 | `02_dataset_survey/` |
| 03 Low-level AIDE-style features | 658–1750 | `03_low_level_features_aide_style/` |
| 04 Classical ML (SVM/PCA) | 1751–2380 | `04_classical_ml_pipelines/` |
| 05 CNN baselines (ResNet18 block) | 2381–2583 | `05_cnn_baselines/` |
| 06 Embeddings + t-SNE + UMAP | 2584–3106 | `06_embedding_visualization/` |
| 07 Out-of-lab (NanoBanana, LOMO, JPEG stress) | 3107–4245 | `07_out_of_lab_experiments/` |
| 08 News image pairing / prep (v1 triplets) | 4246–4794 | `08_news_image_edit_dataset_generation/` |
| 09 Final analysis (news edits v2) | 4795–end | `09_final_analysis_on_news_edits/` |

**Note:** Later slices assume **imports, paths, and in-memory variables** from earlier slices (for example `df_paths1`, trained models). They are **not** standalone runnable scripts unless you run `notebooks/from_code_compilation_COMPLETE.py` from the top or refactor shared setup into `src/`. This split is for **organization and provenance** only.
