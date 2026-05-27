"""Split creation, metrics, and reproducibility helpers."""

import random
import numpy as np
import torch
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import classification_report, cohen_kappa_score, confusion_matrix


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_splits(csv_path: str, out_path: str, val_frac: float = 0.15, test_frac: float = 0.15, seed: int = 42):
    """
    Stratified train/val/test split saved back to CSV with a 'split' column.
    Stratifies by density label so class balance is preserved in each split.
    """
    df = pd.read_csv(csv_path)
    df["split"] = "train"

    sss_test = StratifiedShuffleSplit(n_splits=1, test_size=test_frac, random_state=seed)
    train_val_idx, test_idx = next(sss_test.split(df, df["Labels"]))
    df.loc[df.index[test_idx], "split"] = "test"

    df_trainval = df.iloc[train_val_idx]
    val_frac_adjusted = val_frac / (1 - test_frac)
    sss_val = StratifiedShuffleSplit(n_splits=1, test_size=val_frac_adjusted, random_state=seed)
    rel_train_idx, rel_val_idx = next(sss_val.split(df_trainval, df_trainval["Labels"]))
    df.loc[df_trainval.index[rel_val_idx], "split"] = "val"

    df.to_csv(out_path, index=False)
    counts = df.groupby(["split", "Labels"]).size().unstack(fill_value=0)
    print("Split distribution:\n", counts)
    return df


def print_metrics(y_true, y_pred, label_names=("A", "B", "C", "D")):
    print(classification_report(y_true, y_pred, target_names=label_names))
    kappa = cohen_kappa_score(y_true, y_pred, weights="linear")
    print(f"Linear weighted kappa: {kappa:.4f}")
    cm = confusion_matrix(y_true, y_pred)
    print("Confusion matrix (rows=true, cols=pred):")
    print(pd.DataFrame(cm, index=list(label_names), columns=list(label_names)))
    return kappa
