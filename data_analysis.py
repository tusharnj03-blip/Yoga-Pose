"""
data_analysis.py
-----------------
Standalone analysis script (mirrors the explore.ipynb notebook).
Run directly with:
    python data_analysis.py

Or copy each section into a Jupyter notebook cell-by-cell.

Produces:
    data/analysis_class_distribution.png
    data/analysis_pca_2d.png
    data/analysis_tsne_2d.png
    data/analysis_landmark_heatmap.png
"""

import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from pathlib import Path

# ── optional heavy deps (skip gracefully if missing) ─────────────────────────
try:
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import LabelEncoder
    from sklearn.manifold import TSNE
    SKLEARN_OK = True
except ImportError:
    SKLEARN_OK = False
    print("[warn] scikit-learn not available – PCA/t-SNE plots skipped")

DATA_DIR = Path("data")
CSV_PATH = DATA_DIR / "yoga_landmarks.csv"

# ── colour palette (matches app.py) ──────────────────────────────────────────
POSE_COLORS = {
    "tree":                "#e94560",
    "warrior":             "#f5a623",
    "downdog":             "#7ed321",
    "cobra":               "#50e3c2",
    "chair":               "#bd10e0",
    "triangle":            "#4a90e2",
    "mountain":            "#a8edea",
    "plank":               "#ff6b6b",
    "seated_forward_bend": "#c3f584",
}
DARK_BG   = "#1a1a2e"
PANEL_BG  = "#16213e"
SPINE_COL = "#0f3460"


def dark_style(fig, axes):
    """Apply consistent dark theme to a figure."""
    fig.patch.set_facecolor(DARK_BG)
    for ax in (axes if hasattr(axes, "__iter__") else [axes]):
        ax.set_facecolor(PANEL_BG)
        for spine in ax.spines.values():
            spine.set_edgecolor(SPINE_COL)
        ax.tick_params(colors="white")
        ax.xaxis.label.set_color("white")
        ax.yaxis.label.set_color("white")
        ax.title.set_color("white")
        ax.grid(True, color=SPINE_COL, linewidth=0.5, linestyle="--", alpha=0.5)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  LOAD DATA
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("Yoga Pose AI — Data Analysis")
print("=" * 60)

if not CSV_PATH.exists():
    print(f"[ERROR] {CSV_PATH} not found. Run generate_landmark_data.py first.")
    sys.exit(1)

df = pd.read_csv(CSV_PATH)
X  = df.drop(columns=["filename", "label"]).values.astype(np.float32)
y  = df["label"].values
classes = sorted(df["label"].unique())

print(f"\nDataset: {len(df):,} rows  |  {len(classes)} classes  |  {X.shape[1]} features")
print("\nClass distribution:")
counts = df["label"].value_counts().sort_index()
for cls, n in counts.items():
    bar = "█" * (n // 10)
    print(f"  {cls:<25} {n:>4}  {bar}")


# ─────────────────────────────────────────────────────────────────────────────
# 2.  CLASS DISTRIBUTION BAR CHART
# ─────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(12, 4.5))
dark_style(fig, ax)

colors = [POSE_COLORS.get(c, "#888") for c in counts.index]
bars   = ax.bar(counts.index, counts.values, color=colors, width=0.6, edgecolor="none")
for bar, val in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
            str(val), ha="center", va="bottom", color="white", fontsize=9, fontweight="bold")

ax.set_title("Class Distribution", fontsize=14, fontweight="bold")
ax.set_xlabel("Pose")
ax.set_ylabel("Samples")
ax.set_ylim(0, counts.max() * 1.15)
plt.xticks(rotation=30, ha="right", color="white")
plt.tight_layout()
out = DATA_DIR / "analysis_class_distribution.png"
plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print(f"\n[1] Class distribution → {out}")


# ─────────────────────────────────────────────────────────────────────────────
# 3.  PCA 2-D SCATTER
# ─────────────────────────────────────────────────────────────────────────────
if SKLEARN_OK:
    le   = LabelEncoder().fit(classes)
    y_enc = le.transform(y)

    pca    = PCA(n_components=2, random_state=42)
    X_pca  = pca.fit_transform(X)

    fig, ax = plt.subplots(figsize=(9, 7))
    dark_style(fig, ax)

    for i, cls in enumerate(classes):
        mask = y_enc == i
        ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
                   color=POSE_COLORS.get(cls, "#888"),
                   alpha=0.45, s=14, label=cls, edgecolors="none")

    ax.set_title(
        f"PCA 2-D Projection  "
        f"(var explained: {pca.explained_variance_ratio_.sum()*100:.1f}%)",
        fontsize=13, fontweight="bold"
    )
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    leg = ax.legend(framealpha=0.2, facecolor=DARK_BG, labelcolor="white",
                    fontsize=8, ncol=3, loc="upper right")
    plt.tight_layout()
    out = DATA_DIR / "analysis_pca_2d.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"[2] PCA 2-D projection → {out}")

    # ── t-SNE
    print("[3] Computing t-SNE (may take ~20 s)…")
    tsne   = TSNE(n_components=2, perplexity=40, random_state=42, max_iter=1000)
    sample_idx = np.random.default_rng(42).choice(len(X), min(1800, len(X)), replace=False)
    X_tsne = tsne.fit_transform(X[sample_idx])

    fig, ax = plt.subplots(figsize=(9, 7))
    dark_style(fig, ax)

    for i, cls in enumerate(classes):
        mask = y_enc[sample_idx] == i
        ax.scatter(X_tsne[mask, 0], X_tsne[mask, 1],
                   color=POSE_COLORS.get(cls, "#888"),
                   alpha=0.5, s=14, label=cls, edgecolors="none")

    ax.set_title("t-SNE 2-D Projection (sample 1,800)", fontsize=13, fontweight="bold")
    ax.set_xlabel("t-SNE dim 1")
    ax.set_ylabel("t-SNE dim 2")
    leg = ax.legend(framealpha=0.2, facecolor=DARK_BG, labelcolor="white",
                    fontsize=8, ncol=3, loc="upper right")
    plt.tight_layout()
    out = DATA_DIR / "analysis_tsne_2d.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"    t-SNE 2-D projection → {out}")


# ─────────────────────────────────────────────────────────────────────────────
# 4.  PER-LANDMARK MEAN POSITION HEATMAP  (x, y per landmark, per class)
# ─────────────────────────────────────────────────────────────────────────────
KEY_LM_NAMES = {
    0:  "nose",
    11: "l_shoulder", 12: "r_shoulder",
    13: "l_elbow",    14: "r_elbow",
    15: "l_wrist",    16: "r_wrist",
    23: "l_hip",      24: "r_hip",
    25: "l_knee",     26: "r_knee",
    27: "l_ankle",    28: "r_ankle",
}
KEY_LM_IDX = sorted(KEY_LM_NAMES)

# Build matrix: (n_classes × n_key_lm)  for x-coord and y-coord separately
x_matrix = np.zeros((len(classes), len(KEY_LM_IDX)))
y_matrix = np.zeros((len(classes), len(KEY_LM_IDX)))

feat_cols = [c for c in df.columns if c not in ("filename", "label")]
for ci, cls in enumerate(classes):
    sub = df[df["label"] == cls]
    for ki, lm_i in enumerate(KEY_LM_IDX):
        x_matrix[ci, ki] = sub[f"lm_{lm_i}_x"].mean()
        y_matrix[ci, ki] = sub[f"lm_{lm_i}_y"].mean()

lm_labels  = [KEY_LM_NAMES[i] for i in KEY_LM_IDX]

fig, axes = plt.subplots(1, 2, figsize=(16, 5))
dark_style(fig, axes)
fig.suptitle("Mean Landmark Positions per Class", color="white",
             fontsize=14, fontweight="bold")

for ax, matrix, title, cmap in [
    (axes[0], x_matrix, "X-coordinate (normalised 0→1 = left→right)", "coolwarm"),
    (axes[1], y_matrix, "Y-coordinate (normalised 0→1 = top→bottom)", "RdYlGn_r"),
]:
    sns.heatmap(matrix, ax=ax,
                xticklabels=lm_labels, yticklabels=classes,
                cmap=cmap, vmin=0, vmax=1,
                linewidths=0.5, linecolor="#0f3460",
                annot=True, fmt=".2f", annot_kws={"size": 7, "color": "white"})
    ax.set_title(title, color="white", fontsize=10)
    ax.tick_params(colors="white", labelsize=8)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    cbar = ax.collections[0].colorbar
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(plt.getp(cbar.ax, "yticklabels"), color="white")

plt.tight_layout()
out = DATA_DIR / "analysis_landmark_heatmap.png"
plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print(f"[4] Landmark heatmap → {out}")


# ─────────────────────────────────────────────────────────────────────────────
# 5.  FEATURE IMPORTANCE  (variance across classes — proxy for discriminability)
# ─────────────────────────────────────────────────────────────────────────────
if SKLEARN_OK:
    # Compute between-class variance for each of the 132 features
    class_means = np.array([X[y == cls].mean(axis=0) for cls in classes])
    between_var = class_means.var(axis=0)

    # Top 20 most discriminative features
    top20_idx  = np.argsort(between_var)[::-1][:20]
    top20_vals = between_var[top20_idx]
    top20_lbl  = []
    for idx in top20_idx:
        lm_i     = idx // 4
        attr     = ["x", "y", "z", "v"][idx % 4]
        lm_name  = KEY_LM_NAMES.get(lm_i, f"lm{lm_i}")
        top20_lbl.append(f"{lm_name}.{attr}")

    fig, ax = plt.subplots(figsize=(12, 4.5))
    dark_style(fig, ax)
    bar_cols = [f"hsl({int(i/20*260)}, 70%, 55%)" for i in range(20)]
    bars = ax.barh(top20_lbl[::-1], top20_vals[::-1],
                   color="#e94560", edgecolor="none")
    ax.set_title("Top 20 Most Discriminative Features (between-class variance)",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Between-class variance")
    plt.tight_layout()
    out = DATA_DIR / "analysis_feature_importance.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"[5] Feature importance → {out}")

print("\nAll analysis complete. Outputs saved to data/analysis_*.png")
