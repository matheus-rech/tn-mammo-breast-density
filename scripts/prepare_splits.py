"""
Create stratified train/val/test splits and save to TNMammo_labels_split.csv.
Run once before training.

    python scripts/prepare_splits.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.utils import make_splits

CSV_IN  = "tn-mammo-breast-density/TNMammo/TNMammo_labels.csv"
CSV_OUT = "tn-mammo-breast-density/TNMammo/TNMammo_labels_split.csv"

if __name__ == "__main__":
    make_splits(CSV_IN, CSV_OUT, val_frac=0.15, test_frac=0.15, seed=42)
    print(f"\nSaved to {CSV_OUT}")
