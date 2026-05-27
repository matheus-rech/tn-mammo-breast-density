# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository Overview

This is a **medical imaging dataset repository** — there is no application code. It contains the **TNMammo dataset**: 676 Vietnamese mammography exams collected at Thong Nhat Hospital (Ho Chi Minh City) between January 2022 and June 2024, annotated for breast density classification.

## Dataset Structure

```
tn-mammo-breast-density/
└── TNMammo/
    ├── images/
    │   └── <encrypted_patient_ID>/   # 676 directories
    │       ├── left_cc.jpg
    │       ├── left_mlo.jpg
    │       ├── right_cc.jpg
    │       └── right_mlo.jpg
    └── TNMammo_labels.csv            # ID, Labels (A–D), Age (18–91)
```

## Labels

`TNMammo_labels.csv` has three columns:
- `ID`: encrypted patient identifier (matches image folder name)
- `Labels`: ACR breast density category — `A` (almost entirely fatty) through `D` (extremely dense)
- `Age`: integer, range 18–91

## Key Constraints for ML Work

- **676 exams total** — too small to train large models from scratch; transfer learning or fine-tuning is recommended.
- **Multi-view**: each case has exactly 4 views (L/R × CC/MLO). Single-view and multi-view fusion approaches are both viable.
- **No lesion annotations** — only density labels. Cannot be used for detection/segmentation tasks.
- **Single-site data** — from one hospital with one imaging device; external validation is important.
- **No test set provided** — researchers must define their own train/val/test split. Stratify by density class to avoid imbalance.

## Pipeline Commands

```bash
# 1. Create environment and install deps (run once)
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Create stratified train/val/test split (run once)
python scripts/prepare_splits.py
# → writes TNMammo_labels_split.csv (70/15/15, stratified by density class)

# 3. Exploratory data analysis
python scripts/eda.py
# → experiments/eda/{density_distribution,age_by_density,age_density_scatter,sample_grid}.png

# 4. Train
python scripts/train.py --mode multi              # multi-view (recommended)
python scripts/train.py --mode single --view left_cc  # single-view baseline

# 5. Audit / evaluate on held-out test set
python scripts/audit.py --checkpoint experiments/multi/best.pt --mode multi
python scripts/audit.py --checkpoint experiments/single_left_cc/best.pt --mode single --view left_cc

# 6. View-consistency audit (flags images where L-CC and L-MLO disagree)
python scripts/audit.py --checkpoint experiments/single_left_cc/best.pt --mode consistency
```

## Code Architecture

```
src/
  dataset.py   — TNMammoDataset (single-view) and TNMammoMultiViewDataset (4-view)
  model.py     — build_single_view_model() + MultiViewFusionModel (shared-weight late fusion)
  utils.py     — make_splits(), print_metrics(), seed_everything()
scripts/
  prepare_splits.py  — one-time split creation
  eda.py             — generates 4 diagnostic figures
  train.py           — training loop with cosine LR and class-balanced loss
  audit.py           — test-set evaluation + view-consistency analysis
experiments/          — all outputs land here (gitignored checkpoints)
```

**Key design choices:**
- `MultiViewFusionModel` uses a **single shared EfficientNet-B0 backbone** for all 4 views (Siamese-style), then mean-pools the embeddings. Sharing weights is critical regularization at 676 cases.
- Training uses **class-balanced `CrossEntropyLoss`** because class B/C dominate over A/D.
- Primary metric is **linear weighted kappa** (standard for ordinal density grading), not accuracy.

## Ethics and Access

- Ethical approval: Certificate No. 43/2024/CN-BVTN-HDDD (Thong Nhat Hospital Ethics Committee, 04 March 2024).
- Dataset is hosted on PhysioNet; use must comply with PhysioNet's data use agreement.
- Patient IDs are encrypted — do not attempt to de-identify or reverse-engineer IDs.
