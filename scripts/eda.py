"""
Exploratory data analysis for TNMammo.
Outputs plots to experiments/eda/

    python scripts/eda.py

Figures produced:
  - density_distribution.png   — class counts
  - age_by_density.png         — violin + strip per density class
  - age_density_scatter.png    — scatter with regression line (age-density trend)
  - sample_grid.png            — one case per density class, all 4 views
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from PIL import Image
import numpy as np

OUT_DIR   = "experiments/eda"
CSV_PATH  = "tn-mammo-breast-density/TNMammo/TNMammo_labels.csv"
IMGS_DIR  = "tn-mammo-breast-density/TNMammo/images"
VIEWS     = ["left_cc", "left_mlo", "right_cc", "right_mlo"]
DENSITY_ORDER = ["A", "B", "C", "D"]

os.makedirs(OUT_DIR, exist_ok=True)
df = pd.read_csv(CSV_PATH)


# ── 1. Density distribution ──────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6, 4))
counts = df["Labels"].value_counts().reindex(DENSITY_ORDER)
bars = ax.bar(DENSITY_ORDER, counts, color=sns.color_palette("Blues_d", 4))
for bar, n in zip(bars, counts):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2, str(n),
            ha="center", va="bottom", fontsize=10)
ax.set_xlabel("ACR Breast Density Category")
ax.set_ylabel("Number of Cases")
ax.set_title("TNMammo — Density Distribution (n=676)")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/density_distribution.png", dpi=150)
plt.close()
print("density_distribution.png saved")


# ── 2. Age by density class ───────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 5))
sns.violinplot(data=df, x="Labels", y="Age", order=DENSITY_ORDER,
               palette="Blues", inner=None, ax=ax, alpha=0.6)
sns.stripplot(data=df, x="Labels", y="Age", order=DENSITY_ORDER,
              color="navy", size=2, alpha=0.4, jitter=True, ax=ax)
ax.set_xlabel("ACR Breast Density Category")
ax.set_ylabel("Age (years)")
ax.set_title("Age Distribution by Density Class")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/age_by_density.png", dpi=150)
plt.close()
print("age_by_density.png saved")


# ── 3. Age–density ordinal scatter + regression ───────────────────────────────
df["density_ord"] = df["Labels"].map({"A": 0, "B": 1, "C": 2, "D": 3})
fig, ax = plt.subplots(figsize=(7, 4))
ax.scatter(df["Age"], df["density_ord"] + np.random.uniform(-0.15, 0.15, len(df)),
           alpha=0.3, s=8, color="steelblue")
# polynomial regression line
z = np.polyfit(df["Age"], df["density_ord"], 1)
xs = np.linspace(df["Age"].min(), df["Age"].max(), 200)
ax.plot(xs, np.polyval(z, xs), color="red", linewidth=2, label=f"y = {z[0]:.4f}x + {z[1]:.2f}")
ax.set_yticks([0, 1, 2, 3])
ax.set_yticklabels(DENSITY_ORDER)
ax.set_xlabel("Age (years)")
ax.set_ylabel("Density Category (ordinal)")
ax.set_title("Age vs. Breast Density (TNMammo)")
ax.legend()
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/age_density_scatter.png", dpi=150)
plt.close()
print("age_density_scatter.png saved")

corr = df[["Age", "density_ord"]].corr(method="spearman").iloc[0, 1]
print(f"Spearman r(Age, Density): {corr:.3f}")


# ── 4. Sample grid — one case per density class, all 4 views ─────────────────
fig = plt.figure(figsize=(14, 6))
gs = gridspec.GridSpec(4, 4, figure=fig, hspace=0.3, wspace=0.05)
for row_i, density in enumerate(DENSITY_ORDER):
    sample = df[df["Labels"] == density].iloc[0]
    for col_i, view in enumerate(VIEWS):
        img_path = os.path.join(IMGS_DIR, str(sample["ID"]), f"{view}.jpg")
        img = Image.open(img_path).convert("L")
        ax = fig.add_subplot(gs[row_i, col_i])
        ax.imshow(img, cmap="gray")
        ax.axis("off")
        if col_i == 0:
            ax.set_ylabel(f"Class {density}\nAge {sample['Age']}", rotation=0,
                          labelpad=50, va="center", fontsize=9)
        if row_i == 0:
            ax.set_title(view.replace("_", "\n"), fontsize=8)
plt.suptitle("TNMammo — Sample Views per Density Class", fontsize=12, y=1.01)
plt.savefig(f"{OUT_DIR}/sample_grid.png", dpi=150, bbox_inches="tight")
plt.close()
print("sample_grid.png saved")

print(f"\nAll figures saved to {OUT_DIR}/")
