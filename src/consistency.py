"""
View-consistency analysis for TNMammo.

Core idea
---------
A calibrated density model should predict the same class from L-CC and L-MLO
(same breast, different projection) and from R-CC and R-MLO. Disagreement is
a free quality signal: it flags cases where image quality, positioning, or
model uncertainty is high — without any extra annotations.

This module provides:
  - view_entropy()          — Shannon entropy over 4 per-view predictions
  - ipsilateral_agreement() — L-CC vs L-MLO and R-CC vs R-MLO agreement rates
  - consistency_dataframe() — full per-case consistency table
  - bootstrap_kappa()       — linear weighted kappa with bootstrap 95% CI
  - flag_low_quality()      — cases above an entropy threshold
  - age_stratified_consistency() — consistency vs age bins (publication table)
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

DENSITY_CLASSES = ["A", "B", "C", "D"]
LABEL_TO_IDX    = {c: i for i, c in enumerate(DENSITY_CLASSES)}
IDX_TO_LABEL    = {i: c for c, i in LABEL_TO_IDX.items()}


# ── Entropy ──────────────────────────────────────────────────────────────────

def _label_distribution(labels: list[str]) -> np.ndarray:
    """Empirical class probability vector over a list of predicted labels."""
    counts = np.array([labels.count(c) for c in DENSITY_CLASSES], dtype=float)
    return counts / counts.sum()


def view_entropy(predictions: dict[str, str]) -> float:
    """
    Shannon entropy (nats) of the empirical distribution over 4 per-view
    predictions for one case.

    predictions: {"left_cc": "B", "left_mlo": "B", "right_cc": "C", "right_mlo": "B"}

    Returns 0.0 when all views agree; ln(4) ≈ 1.386 when all views predict
    a different class (maximum disorder).
    """
    labels = list(predictions.values())
    p = _label_distribution(labels)
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)))


def ipsilateral_agreement(predictions: dict[str, str]) -> dict[str, bool]:
    """
    Returns agreement flags for the two ipsilateral view pairs:
      left:  left_cc vs left_mlo
      right: right_cc vs right_mlo
    """
    return {
        "left_agree":  predictions["left_cc"]  == predictions["left_mlo"],
        "right_agree": predictions["right_cc"] == predictions["right_mlo"],
    }


# ── Per-case consistency dataframe ───────────────────────────────────────────

def consistency_dataframe(prediction_rows: list[dict]) -> pd.DataFrame:
    """
    Build a per-case consistency DataFrame from a list of dicts, each with:
      {"ID", "true", "left_cc", "left_mlo", "right_cc", "right_mlo"}

    Adds columns:
      entropy           — 4-view Shannon entropy
      left_agree        — L-CC == L-MLO
      right_agree       — R-CC == R-MLO
      bilateral_agree   — both ipsilateral pairs agree
      mode_pred         — most common prediction among the 4 views
      n_unique_preds    — number of distinct predictions across 4 views
      max_ordinal_gap   — max |ordinal(pred_i) - ordinal(pred_j)| across view pairs
    """
    rows = []
    for r in prediction_rows:
        preds = {v: r[v] for v in ["left_cc", "left_mlo", "right_cc", "right_mlo"]}
        ent   = view_entropy(preds)
        ipa   = ipsilateral_agreement(preds)

        pred_labels = list(preds.values())
        from collections import Counter
        mode_pred  = Counter(pred_labels).most_common(1)[0][0]
        n_unique   = len(set(pred_labels))

        ordinals  = [LABEL_TO_IDX[p] for p in pred_labels]
        max_gap   = max(abs(ordinals[i] - ordinals[j])
                        for i in range(4) for j in range(i + 1, 4))

        rows.append({
            "ID":              r["ID"],
            "true":            r["true"],
            "left_cc":         r["left_cc"],
            "left_mlo":        r["left_mlo"],
            "right_cc":        r["right_cc"],
            "right_mlo":       r["right_mlo"],
            "mode_pred":       mode_pred,
            "entropy":         round(ent, 4),
            "left_agree":      ipa["left_agree"],
            "right_agree":     ipa["right_agree"],
            "bilateral_agree": ipa["left_agree"] and ipa["right_agree"],
            "n_unique_preds":  n_unique,
            "max_ordinal_gap": max_gap,
        })
    return pd.DataFrame(rows)


# ── Bootstrap kappa ───────────────────────────────────────────────────────────

def bootstrap_kappa(
    y_true: list[int],
    y_pred: list[int],
    n_bootstrap: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict:
    """
    Linear weighted Cohen's kappa with percentile bootstrap confidence interval.

    Returns
    -------
    dict with keys: kappa, ci_lower, ci_upper, ci_level, n_bootstrap
    """
    rng    = np.random.default_rng(seed)
    y_t    = np.array(y_true)
    y_p    = np.array(y_pred)
    n      = len(y_t)
    point  = cohen_kappa_score(y_t, y_p, weights="linear")

    boot_kappas = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        k   = cohen_kappa_score(y_t[idx], y_p[idx], weights="linear")
        boot_kappas.append(k)

    boot_kappas = np.array(boot_kappas)
    alpha  = (1 - ci) / 2
    lo, hi = np.percentile(boot_kappas, [alpha * 100, (1 - alpha) * 100])

    return {
        "kappa":       round(float(point), 4),
        "ci_lower":    round(float(lo), 4),
        "ci_upper":    round(float(hi), 4),
        "ci_level":    ci,
        "n_bootstrap": n_bootstrap,
    }


# ── Quality flagging ──────────────────────────────────────────────────────────

def flag_low_quality(df: pd.DataFrame, entropy_threshold: float = 0.5) -> pd.DataFrame:
    """
    Return cases where entropy exceeds the threshold.
    Default threshold of 0.5 nats corresponds to ~3 of 4 views disagreeing.
    Cases are sorted by entropy descending (worst first).
    """
    flagged = df[df["entropy"] > entropy_threshold].copy()
    return flagged.sort_values("entropy", ascending=False)


# ── Age-stratified consistency ────────────────────────────────────────────────

def age_stratified_consistency(df: pd.DataFrame, age_col: str = "Age") -> pd.DataFrame:
    """
    Compute bilateral agreement rate and mean entropy per age bin.

    Age bins follow the standard peri-menopausal stratification used in
    breast density literature: <40, 40-49, 50-59, 60-69, >=70.

    Returns a summary DataFrame suitable for a publication table.
    """
    bins   = [0, 39, 49, 59, 69, 120]
    labels = ["<40", "40-49", "50-59", "60-69", ">=70"]
    df     = df.copy()
    df["age_bin"] = pd.cut(df[age_col], bins=bins, labels=labels, right=True)

    summary = (
        df.groupby("age_bin", observed=True)
        .agg(
            n               = ("ID",              "count"),
            bilateral_agree = ("bilateral_agree", "mean"),
            mean_entropy    = ("entropy",          "mean"),
            left_agree      = ("left_agree",       "mean"),
            right_agree     = ("right_agree",      "mean"),
        )
        .round(3)
        .reset_index()
    )

    # Spearman correlation between age and entropy (if age is available)
    if age_col in df.columns:
        rho, pval = spearmanr(df[age_col].dropna(),
                              df.loc[df[age_col].notna(), "entropy"])
        summary.attrs["spearman_rho"]   = round(float(rho), 3)
        summary.attrs["spearman_pval"]  = round(float(pval), 4)

    return summary
