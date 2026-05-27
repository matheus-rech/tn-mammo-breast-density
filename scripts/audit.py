"""
Cross-population audit: evaluate a trained model on the TNMammo test set.

Standard audit (single-view):
    python scripts/audit.py --checkpoint experiments/single_left_cc/best.pt --mode single --view left_cc

Multi-view audit:
    python scripts/audit.py --checkpoint experiments/multi/best.pt --mode multi

View-consistency audit (L-CC vs L-MLO agreement per case):
    python scripts/audit.py --checkpoint experiments/single_left_cc/best.pt --mode consistency

Outputs saved to experiments/audit_<mode>/
"""

import sys
import os
import argparse
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import torch
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix
from tqdm import tqdm

from src.dataset import (
    TNMammoDataset, TNMammoMultiViewDataset,
    get_transforms, IDX_TO_LABEL, LABEL_TO_IDX,
)
from src.model import build_single_view_model, MultiViewFusionModel
from src.utils import print_metrics

SPLIT_CSV       = "tn-mammo-breast-density/TNMammo/TNMammo_labels_split.csv"
IMGS_DIR        = "tn-mammo-breast-density/TNMammo/images"
DENSITY_CLASSES = ["A", "B", "C", "D"]
PAIRED_VIEWS    = ["left_cc", "left_mlo"]


def collate_multiview(batch):
    views_list, labels, ids = zip(*batch)
    n_views = len(views_list[0])
    views = [torch.stack([v[i] for v in views_list]) for i in range(n_views)]
    return views, torch.tensor(labels), list(ids)


def load_model(checkpoint, multiview, device):
    if multiview:
        model = MultiViewFusionModel(pretrained=False).to(device)
    else:
        model = build_single_view_model(pretrained=False).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.eval()
    return model


@torch.no_grad()
def predict_loader(model, loader, device, multiview):
    all_true, all_pred, all_ids = [], [], []
    for batch in tqdm(loader, desc="Evaluating"):
        if multiview:
            views, labels, ids = batch
            logits = model([v.to(device) for v in views])
        else:
            images, labels, ids = batch
            logits = model(images.to(device))
        preds = logits.argmax(dim=1)
        all_true.extend(labels.tolist())
        all_pred.extend(preds.cpu().tolist())
        all_ids.extend(ids)
    return all_true, all_pred, all_ids


def plot_confusion_matrix(y_true, y_pred, out_path):
    cm = confusion_matrix(y_true, y_pred, normalize="true")
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=DENSITY_CLASSES, yticklabels=DENSITY_CLASSES, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Normalized Confusion Matrix — Test Set")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved: {out_path}")


@torch.no_grad()
def view_consistency_audit(model, df_test, device, out_dir):
    """
    Predict from L-CC and L-MLO separately for every test case.
    Measure agreement rate; flag disagreements for QC review.
    """
    tf = get_transforms(train=False)
    results = []

    for _, row in tqdm(df_test.iterrows(), total=len(df_test), desc="Consistency"):
        preds = {}
        for view in PAIRED_VIEWS:
            img_path = os.path.join(IMGS_DIR, str(row["ID"]), f"{view}.jpg")
            img      = Image.open(img_path).convert("RGB")
            tensor   = tf(img).unsqueeze(0).to(device)
            logit    = model(tensor)
            preds[view] = IDX_TO_LABEL[logit.argmax(dim=1).item()]

        results.append({
            "ID":           row["ID"],
            "true":         row["Labels"],
            "left_cc_pred": preds["left_cc"],
            "left_mlo_pred":preds["left_mlo"],
            "consistent":   preds["left_cc"] == preds["left_mlo"],
        })

    res_df      = pd.DataFrame(results)
    agree_rate  = res_df["consistent"].mean()
    disagree_df = res_df[~res_df["consistent"]]

    print(f"\nL-CC / L-MLO agreement rate : {agree_rate:.1%}")
    print(f"Cases with view disagreement: {len(disagree_df)} / {len(res_df)}")

    res_df.to_csv(os.path.join(out_dir, "view_consistency.csv"), index=False)

    # Heatmap of disagreement patterns
    pivot = (disagree_df
             .groupby(["left_cc_pred", "left_mlo_pred"])
             .size()
             .unstack(fill_value=0)
             .reindex(index=DENSITY_CLASSES, columns=DENSITY_CLASSES, fill_value=0))
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(pivot, annot=True, fmt="d", cmap="Oranges", ax=ax)
    ax.set_title(f"L-CC vs L-MLO Disagreements (n={len(disagree_df)})")
    ax.set_xlabel("L-MLO Prediction")
    ax.set_ylabel("L-CC Prediction")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "view_consistency.png"), dpi=150)
    plt.close()
    print(f"Saved: {out_dir}/view_consistency.png")


def main(args):
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Device: {device}")

    out_dir = os.path.join("experiments", f"audit_{args.mode}")
    os.makedirs(out_dir, exist_ok=True)

    df      = pd.read_csv(SPLIT_CSV)
    df_test = df[df["split"] == "test"]
    tf      = get_transforms(train=False, img_size=args.img_size)

    multiview = (args.mode == "multi")
    model     = load_model(args.checkpoint, multiview, device)

    # View-consistency audit uses the single-view model on paired views
    if args.mode == "consistency":
        view_consistency_audit(model, df_test, device, out_dir)
        return

    if multiview:
        ds     = TNMammoMultiViewDataset(df_test, IMGS_DIR, transform=tf)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=4, collate_fn=collate_multiview)
    else:
        ds     = TNMammoDataset(df_test, IMGS_DIR, view=args.view, transform=tf)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=4)

    y_true, y_pred, ids = predict_loader(model, loader, device, multiview)

    print(f"\n── Test set metrics ({len(y_true)} cases) ──")
    kappa = print_metrics(y_true, y_pred)

    plot_confusion_matrix(y_true, y_pred, os.path.join(out_dir, "confusion_matrix.png"))

    results_df = pd.DataFrame({
        "ID":         ids,
        "true_idx":   y_true,
        "pred_idx":   y_pred,
        "true_label": [IDX_TO_LABEL[t] for t in y_true],
        "pred_label": [IDX_TO_LABEL[p] for p in y_pred],
        "correct":    [t == p for t, p in zip(y_true, y_pred)],
    })
    results_df.to_csv(os.path.join(out_dir, "predictions.csv"), index=False)

    summary = {
        "n_test":       len(y_true),
        "accuracy":     round(results_df["correct"].mean(), 4),
        "linear_kappa": round(kappa, 4),
    }
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nResults saved to {out_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--mode",       choices=["single", "multi", "consistency"], default="single")
    parser.add_argument("--view",       default="left_cc",
                        help="single/consistency mode: left_cc | left_mlo | right_cc | right_mlo")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--img-size",   type=int, default=224)
    args = parser.parse_args()
    main(args)
