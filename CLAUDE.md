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

## Ethics and Access

- Ethical approval: Certificate No. 43/2024/CN-BVTN-HDDD (Thong Nhat Hospital Ethics Committee, 04 March 2024).
- Dataset is hosted on PhysioNet; use must comply with PhysioNet's data use agreement.
- Patient IDs are encrypted — do not attempt to de-identify or reverse-engineer IDs.
