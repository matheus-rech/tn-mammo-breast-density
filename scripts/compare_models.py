"""
Side-by-side comparison of single-view, multi-view, and attention-fusion models.

Produces a publication-ready table and bar chart with bootstrap kappa 95% CI.

Usage:
    python scripts/compare_models.py \\
        --single-ckpt experiments/single_left_cc/best.pt \\
        --multi-ckpt  experiments/multi/best.pt \\
        --attn-ckpt   experiments/attention/best.pt

Output -> experiments/comparison/
    model_comparison.csv
    kappa_comparison.png
"""

import sys
import os
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import torch
import pandas as pd
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import (
    TNMammoDataset, TNMammoMultiViewDataset,
    get_transforms, IDX_TO_LABEL,
)
from src.model import build_single_view_model, MultiViewFusionModel, AttentionFusionModel
from src.utils import print_metrics
from src.consistency import bootstrap_kappa

SPLIT_CSV = "tn-mammo-breast-density/TNMammo/TNMammo_labels_split.csv"
IMGS_DIR  = "tn-mammo-breast-density/TNMammo/images"
OUT_DIR   = "experiments/comparison"


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def collate_multiview(batch):
    views_list, labels, ids = zip(*batch)
    n_views = len(views_list[0])
    views = [torch.stack([v[i] for v in views_list]) for i in range(n_views)]
    return views, torch.tensor(labels), list(ids)


@torch.no_grad()
def run_inference(model, loader, device, mode):
    model.eval()
    y_true, y_pred = [], []
    for batch in tqdm(loader, desc=f"  {mode}", leave=False):
        if mode == "single":
            images, labels, _ = batch
            logits = model(images.to(device))
        else:
            views, labels, _ = batch
            out    = model([v.to(device) for v in views])
            logits = out[0] if mode == "attention" else out
        preds = logits.argmax(dim=1)
        y_true.extend(labels.tolist())
        y_pred.extend(preds.cpu().tolist())
    return y_true, y_pred


def evaluate_model(label, ckpt_path, mode, df_test, device, img_size, view):
    tf = get_transforms(train=False, img_size=img_size)

    if mode == "single":
        model  = build_single_view_model(pretrained=False).to(device)
        ds     = TNMammoDataset(df_test, IMGS_DIR, view=view, transform=tf)
        loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=4)
    elif mode == "multi":
        model  = MultiViewFusionModel(pretrained=False).to(device)
        ds     = TNMammoMultiViewDataset(df_test, IMGS_DIR, transform=tf)
        loader = DataLoader(ds, batch_size=16, shuffle=False,
                            num_workers=4, collate_fn=collate_multiview)
    else:
        model  = AttentionFusionModel(pretrained=False).to(device)
        ds     = TNMammoMultiViewDataset(df_test, IMGS_DIR, transform=tf)
        loader = DataLoader(ds, batch_size=16, shuffle=False,
                            num_workers=4, collate_fn=collate_multiview)

    model.load_state_dict(torch.load(ckpt_path, map_location=device))

    y_true, y_pred = run_inference(model, loader, device, mode)
    bk  = bootstrap_kappa(y_true, y_pred, n_bootstrap=2000)
    acc = sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)

    print(f"\n── {label} ──")
    print_metrics(y_true, y_pred)
    print(f"kappa={bk['kappa']}  95% CI [{bk['ci_lower']}, {bk['ci_upper']}]")

    return {
        "model":    label,
        "accuracy": round(acc, 4),
        "kappa":    bk["kappa"],
        "ci_lower": bk["ci_lower"],
        "ci_upper": bk["ci_upper"],
        "n_test":   len(y_true),
    }


def plot_kappa_comparison(results, out_path):
    names   = [r["model"] for r in results]
    kappas  = [r["kappa"] for r in results]
    lowers  = [r["kappa"] - r["ci_lower"] for r in results]
    uppers  = [r["ci_upper"] - r["kappa"] for r in results]
    colors  = ["#4C72B0", "#55A868", "#C44E52"][:len(names)]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(names, kappas, color=colors,
                  yerr=[lowers, uppers], capsize=6,
                  error_kw={"elinewidth": 2})
    for bar, v in zip(bars, kappas):
        ax.text(bar.get_x() + bar.get_width() / 2,
                v + max(uppers) + 0.01,
                f"{v:.3f}", ha="center", va="bottom",
                fontsize=10, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Linear Weighted Kappa (95% CI)")
    ax.set_title("Model Comparison — TNMammo Breast Density")
    ax.axhline(0.6, color="gray",  linestyle=":", linewidth=1,
               label="Substantial agreement (0.6)")
    ax.axhline(0.8, color="green", linestyle=":", linewidth=1,
               label="Almost perfect (0.8)")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved: {out_path}")


def main(args):
    device = get_device()
    print(f"Device: {device}")
    os.makedirs(OUT_DIR, exist_ok=True)

    df      = pd.read_csv(SPLIT_CSV)
    df_test = df[df["split"] == "test"].reset_index(drop=True)

    results = []
    if args.single_ckpt:
        results.append(evaluate_model(
            f"Single-View ({args.view})", args.single_ckpt,
            "single", df_test, device, args.img_size, args.view))
    if args.multi_ckpt:
        results.append(evaluate_model(
            "Multi-View (mean pool)", args.multi_ckpt,
            "multi", df_test, device, args.img_size, args.view))
    if args.attn_ckpt:
        results.append(evaluate_model(
            "Multi-View (attention)", args.attn_ckpt,
            "attention", df_test, device, args.img_size, args.view))

    if not results:
        print("No checkpoints provided.")
        return

    comp_df = pd.DataFrame(results)
    comp_df.to_csv(os.path.join(OUT_DIR, "model_comparison.csv"), index=False)
    print(f"\nSaved: {OUT_DIR}/model_comparison.csv")
    print(comp_df.to_string(index=False))

    if len(results) > 1:
        plot_kappa_comparison(results, os.path.join(OUT_DIR, "kappa_comparison.png"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--single-ckpt", default=None)
    parser.add_argument("--multi-ckpt",  default=None)
    parser.add_argument("--attn-ckpt",   default=None)
    parser.add_argument("--view",        default="left_cc")
    parser.add_argument("--img-size",    type=int, default=224)
    args = parser.parse_args()
    main(args)
