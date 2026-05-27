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

# 4. Train (train all three for the comparison table)
python scripts/train.py --mode single --view left_cc   # single-view baseline
python scripts/train.py --mode multi                   # mean-pool fusion
python scripts/train.py --mode attention               # attention-weighted fusion

# 5. Standard test-set evaluation
python scripts/audit.py --checkpoint experiments/attention/best.pt --mode multi

# 6. Consistency audit (novel QC signal — entropy across all 4 views)
python scripts/consistency_audit.py \
    --single-ckpt experiments/single_left_cc/best.pt \
    --attn-ckpt   experiments/attention/best.pt
# → per_case_consistency.csv, flagged_cases.csv, bootstrap_kappa.json, age_stratified.csv, 5 figures

# 7. Publication comparison table with bootstrap kappa 95% CI
python scripts/compare_models.py \
    --single-ckpt experiments/single_left_cc/best.pt \
    --multi-ckpt  experiments/multi/best.pt \
    --attn-ckpt   experiments/attention/best.pt
# → experiments/comparison/model_comparison.csv + kappa_comparison.png
```

## Code Architecture

```
src/
  dataset.py      — TNMammoDataset (single-view) and TNMammoMultiViewDataset (4-view)
  model.py        — build_single_view_model() | MultiViewFusionModel (mean pool)
                    AttentionFusionModel (learned per-view weights, returns attn alongside logits)
                    MCDropoutModel (wraps any model for uncertainty estimation)
  utils.py        — make_splits(), print_metrics(), seed_everything(), bootstrap_kappa()
  consistency.py  — view_entropy(), consistency_dataframe(), bootstrap_kappa(),
                    flag_low_quality(), age_stratified_consistency()
scripts/
  prepare_splits.py    — one-time stratified split
  eda.py               — 4 diagnostic figures
  train.py             — training loop (single / multi / attention modes)
  audit.py             — standard test-set evaluation
  consistency_audit.py — 4-view entropy QC audit (novel contribution)
  compare_models.py    — side-by-side kappa comparison with bootstrap CI
experiments/            — all outputs land here (checkpoints gitignored)
```

## Key Design Choices

- **Shared-weight backbone**: `MultiViewFusionModel` and `AttentionFusionModel` use a single EfficientNet-B0 for all 4 views (Siamese-style). Critical regularization at 676 cases.
- **Attention fusion**: `AttentionFusionModel` learns per-view importance via a 2-layer MLP → softmax. Returns `(logits, attn_weights)` — attention weights are the interpretability artifact.
- **Class-balanced loss**: `CrossEntropyLoss(weight=1/class_count)` because B/C dominate.
- **Primary metric**: Linear weighted kappa (ordinal). Confusing A↔D penalized more than B↔C. All reported metrics include bootstrap 95% CI.
- **Consistency audit**: Per-case Shannon entropy over 4 independent view predictions. Entropy > 0.5 nats flags cases for QC without any extra annotations. Age-stratified analysis tests the peri-menopausal density decline hypothesis.

## Ethics and Access

- Ethical approval: Certificate No. 43/2024/CN-BVTN-HDDD (Thong Nhat Hospital Ethics Committee, 04 March 2024).
- Dataset is hosted on PhysioNet; use must comply with PhysioNet's data use agreement.
- Patient IDs are encrypted — do not attempt to de-identify or reverse-engineer IDs.
