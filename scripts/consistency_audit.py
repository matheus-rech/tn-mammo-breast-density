"""
Comprehensive view-consistency audit for TNMammo.

Novel contribution: treats per-view prediction entropy as a free QC signal —
no extra annotations needed. High entropy flags cases where image quality,
patient positioning, or model uncertainty is elevated.

Usage
-----
# After training single_left_cc model:
python scripts/consistency_audit.py --single-ckpt experiments/single_left_cc/best.pt

# With optional attention model to compare attention weights vs entropy:
python scripts/consistency_audit.py \\
    --single-ckpt experiments/single_left_cc/best.pt \\
    --attn-ckpt   experiments/attention/best.pt

Outputs -> experiments/consistency_audit/
  per_case_consistency.csv
  flagged_cases.csv
  bootstrap_kappa.json
  age_stratified.csv
  consistency_overview.png
  entropy_by_density.png
  attention_weights.csv  (optional)
  attention_weights.png  (optional)
"""

import sys
import os
import json
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from tqdm import tqdm

from src.dataset import get_transforms, IDX_TO_LABEL, LABEL_TO_IDX, VIEWS
from src.model import build_single_view_model, AttentionFusionModel
from src.consistency import (
    consistency_dataframe,
    bootstrap_kappa,
    flag_low_quality,
    age_stratified_consistency,
)

SPLIT_CSV       = "tn-mammo-breast-density/TNMammo/TNMammo_labels_split.csv"
IMGS_DIR        = "tn-mammo-breast-density/TNMammo/images"
DENSITY_CLASSES = ["A", "B", "C", "D"]
OUT_DIR         = "experiments/consistency_audit"


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def predict_all_views(model, df, device, tf):
    """Run single-view model on each of the 4 views per case."""
    model.eval()
    rows = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Per-view inference"):
        entry = {"ID": str(row["ID"]), "true": row["Labels"]}
        for view in VIEWS:
            img_path = os.path.join(IMGS_DIR, str(row["ID"]), f"{view}.jpg")
            img      = Image.open(img_path).convert("RGB")
            tensor   = tf(img).unsqueeze(0).to(device)
            logit    = model(tensor)
            entry[view] = IDX_TO_LABEL[logit.argmax(dim=1).item()]
        rows.append(entry)
    return rows


@torch.no_grad()
def predict_attention_weights(model, df, device, tf):
    """Run AttentionFusionModel; collect per-case attention weights across views."""
    model.eval()
    records = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Attention inference"):
        view_tensors = []
        for view in VIEWS:
            img_path = os.path.join(IMGS_DIR, str(row["ID"]), f"{view}.jpg")
            img      = Image.open(img_path).convert("RGB")
            view_tensors.append(tf(img).unsqueeze(0).to(device))
        logits, attn = model(view_tensors)
        pred    = IDX_TO_LABEL[logits.argmax(dim=1).item()]
        weights = attn.squeeze(0).cpu().numpy()
        records.append({
            "ID":   str(row["ID"]),
            "true": row["Labels"],
            "pred": pred,
            **{f"attn_{v}": float(w) for v, w in zip(VIEWS, weights)},
        })
    return pd.DataFrame(records)


def plot_overview(cons_df, out_path):
    """4-panel summary figure for the consistency audit."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    ax = axes[0, 0]
    ax.hist(cons_df["entropy"], bins=20, color="steelblue", edgecolor="white")
    ax.axvline(0.5, color="red", linestyle="--", label="QC threshold (0.5 nats)")
    ax.set_xlabel("4-View Shannon Entropy (nats)")
    ax.set_ylabel("Cases")
    ax.set_title("Predictive Entropy Distribution")
    ax.legend()

    ax = axes[0, 1]
    agree_rates = (cons_df.groupby("true")["bilateral_agree"]
                   .mean().reindex(DENSITY_CLASSES))
    bars = ax.bar(DENSITY_CLASSES, agree_rates, color=sns.color_palette("Blues_d", 4))
    for bar, v in zip(bars, agree_rates):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01,
                f"{v:.0%}", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.set_xlabel("True Density Class")
    ax.set_ylabel("Bilateral Agreement Rate")
    ax.set_title("View Agreement by Density Class")

    ax = axes[1, 0]
    gap_counts = cons_df["max_ordinal_gap"].value_counts().sort_index()
    ax.bar(gap_counts.index.astype(str), gap_counts.values,
           color="salmon", edgecolor="white")
    ax.set_xlabel("Max Ordinal Gap Between View Predictions")
    ax.set_ylabel("Cases")
    ax.set_title("Ordinal Disagreement Severity")

    ax = axes[1, 1]
    unique_counts = cons_df["n_unique_preds"].value_counts().sort_index()
    ax.pie(unique_counts.values,
           labels=[f"{k} unique pred{'s' if k > 1 else ''}"
                   for k in unique_counts.index],
           autopct="%1.1f%%", colors=sns.color_palette("pastel"))
    ax.set_title("Prediction Diversity Across 4 Views")

    plt.suptitle("TNMammo — 4-View Consistency Audit", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def plot_entropy_by_density(cons_df, out_path):
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.violinplot(data=cons_df, x="true", y="entropy", order=DENSITY_CLASSES,
                   palette="Blues", inner=None, ax=ax, alpha=0.7)
    sns.stripplot(data=cons_df, x="true", y="entropy", order=DENSITY_CLASSES,
                  color="navy", size=3, alpha=0.4, jitter=True, ax=ax)
    ax.axhline(0.5, color="red", linestyle="--", linewidth=1, label="QC threshold")
    ax.set_xlabel("True Density Class")
    ax.set_ylabel("4-View Shannon Entropy (nats)")
    ax.set_title("Predictive Entropy by True Density — Consistency Audit")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved: {out_path}")


def plot_attention_weights(attn_df, out_path):
    attn_cols = [f"attn_{v}" for v in VIEWS]
    melted = attn_df.melt(id_vars=["ID", "true"], value_vars=attn_cols,
                          var_name="view", value_name="weight")
    melted["view"] = melted["view"].str.replace("attn_", "")

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=melted, x="view", y="weight", hue="true",
                hue_order=DENSITY_CLASSES, palette="Blues", ax=ax)
    ax.axhline(0.25, color="gray", linestyle="--", linewidth=1,
               label="Uniform (0.25)")
    ax.set_xlabel("View")
    ax.set_ylabel("Mean Attention Weight")
    ax.set_title("Learned Attention Weights per View — AttentionFusionModel")
    ax.legend(title="True Density")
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
    tf      = get_transforms(train=False, img_size=args.img_size)

    sv_model = build_single_view_model(pretrained=False)
    sv_model.load_state_dict(torch.load(args.single_ckpt, map_location=device))
    sv_model.to(device)

    rows    = predict_all_views(sv_model, df_test, device, tf)
    age_map = (df_test.set_index("ID")["Age"].to_dict()
               if "Age" in df_test.columns else {})
    for r in rows:
        r["Age"] = age_map.get(int(r["ID"]), np.nan)

    cons_df = consistency_dataframe(rows)
    cons_df["true_idx"]      = cons_df["true"].map(LABEL_TO_IDX)
    cons_df["mode_pred_idx"] = cons_df["mode_pred"].map(LABEL_TO_IDX)

    bk = bootstrap_kappa(
        cons_df["true_idx"].tolist(),
        cons_df["mode_pred_idx"].tolist(),
        n_bootstrap=args.n_bootstrap,
    )
    print(f"\nBootstrap kappa (mode prediction, n={len(cons_df)}):")
    print(f"  kappa={bk['kappa']}  95% CI [{bk['ci_lower']}, {bk['ci_upper']}]")

    with open(os.path.join(OUT_DIR, "bootstrap_kappa.json"), "w") as fh:
        json.dump(bk, fh, indent=2)

    left_agree  = cons_df["left_agree"].mean()
    right_agree = cons_df["right_agree"].mean()
    bilat_agree = cons_df["bilateral_agree"].mean()
    all4_agree  = (cons_df["n_unique_preds"] == 1).mean()
    mean_ent    = cons_df["entropy"].mean()

    print(f"\nConsistency summary (n={len(cons_df)} test cases):")
    print(f"  L-CC / L-MLO agreement : {left_agree:.1%}")
    print(f"  R-CC / R-MLO agreement : {right_agree:.1%}")
    print(f"  Bilateral agreement    : {bilat_agree:.1%}")
    print(f"  All-4-views agree      : {all4_agree:.1%}")
    print(f"  Mean 4-view entropy    : {mean_ent:.4f} nats")

    flagged = flag_low_quality(cons_df, entropy_threshold=args.entropy_threshold)
    print(f"\nFlagged cases (entropy > {args.entropy_threshold}): "
          f"{len(flagged)} / {len(cons_df)}")

    if "Age" in cons_df.columns and cons_df["Age"].notna().sum() > 0:
        age_summary = age_stratified_consistency(cons_df)
        print("\nAge-stratified consistency:")
        print(age_summary.to_string(index=False))
        age_summary.to_csv(os.path.join(OUT_DIR, "age_stratified.csv"), index=False)
        rho  = age_summary.attrs.get("spearman_rho", "N/A")
        pval = age_summary.attrs.get("spearman_pval", "N/A")
        print(f"  Spearman r(Age, Entropy): rho={rho}, p={pval}")

    cons_df.to_csv(os.path.join(OUT_DIR, "per_case_consistency.csv"), index=False)
    flagged.to_csv(os.path.join(OUT_DIR, "flagged_cases.csv"), index=False)

    plot_overview(cons_df,       os.path.join(OUT_DIR, "consistency_overview.png"))
    plot_entropy_by_density(cons_df, os.path.join(OUT_DIR, "entropy_by_density.png"))

    if args.attn_ckpt:
        attn_model = AttentionFusionModel(pretrained=False)
        attn_model.load_state_dict(torch.load(args.attn_ckpt, map_location=device))
        attn_model.to(device)
        attn_df = predict_attention_weights(attn_model, df_test, device, tf)
        attn_df.to_csv(os.path.join(OUT_DIR, "attention_weights.csv"), index=False)
        plot_attention_weights(attn_df, os.path.join(OUT_DIR, "attention_weights.png"))

    print(f"\nAll outputs saved to {OUT_DIR}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--single-ckpt",     required=True)
    parser.add_argument("--attn-ckpt",       default=None)
    parser.add_argument("--img-size",         type=int,   default=224)
    parser.add_argument("--entropy-threshold",type=float, default=0.5)
    parser.add_argument("--n-bootstrap",      type=int,   default=2000)
    args = parser.parse_args()
    main(args)
