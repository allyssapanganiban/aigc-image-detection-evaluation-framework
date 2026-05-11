# 07 — Out-of-lab generators (NanoBanana, etc.)

## Report reference

**`Final_Semester_Report.pdf`** — **Out-of-Lab Research**, **Week 6** (*NanoBanana + “Out-of-Lab” Generalization*), and **LOMO** material across NanoBanana / DALL·E 3 / Midjourney: UMAP, kNN, JPEG stress test, and discussion of dataset artifacts.

## Goal

Evaluate whether detectors trained on benchmark mixtures **generalize** to web-style generators and to **held-out** generator families; include stress tests (e.g. JPEG recompression) and content-balancing notes.

## Datasets

Described in the PDF (e.g. **NanoBanana** subset from Hugging Face, pooled real images, **GenImage** / **Midjourney** subsets where used). Paths in code are machine-specific.

## Files in this folder

| File | Description |
|------|-------------|
| **`README.md`** | This page. |
| **`from_code_compilation.py`** | Lines 3107–4245 of the full export (see manifest). |

## How to run

Prepare local copies of the external datasets named in **`Final_Semester_Report.pdf`**, update paths in **`from_code_compilation_COMPLETE.py`**, then run this section after **Week 4–5** cells have defined embedding utilities and models.

**Slice dependency:** assumes context through slice **06**.
