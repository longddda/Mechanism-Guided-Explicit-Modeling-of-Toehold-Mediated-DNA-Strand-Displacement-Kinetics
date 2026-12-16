"""Figure: Original 98-sample latent-factor reference vs validation sequences."""
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUT_PREFIX = BASE_DIR / "figure" / "validation_feature_boxplot_v3"

# Edit these two strings to change the subplot titles.
T_PANEL_TITLE = "T_factor"
M_PANEL_TITLE = "M_factor"

# Controls each subplot's physical height / width. Larger = taller panels.
PANEL_BOX_ASPECT = 5

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 20,
    "axes.spines.right": True,
    "axes.spines.top": True,
    "axes.linewidth": 0.5,
    "axes.titlesize": 20,
    "axes.labelsize": 20,
    "xtick.labelsize": 20,
    "ytick.labelsize": 20,
    "legend.fontsize": 12,
    "legend.frameon": True,
    "figure.facecolor": "white",
})

# Data
val_feat = pd.read_csv(DATA_DIR / "DATASET_10_to_val_predictions_1021.csv")
train_fact = pd.read_csv(DATA_DIR / "train_1021.csv")
test_fact = pd.read_csv(DATA_DIR / "test_1021.csv")
ref_fact = pd.concat([train_fact, test_fact], ignore_index=True)
DISPLAY_SEQ_NAMES = {100, 103, 105}
val_feat = val_feat[val_feat["name"].astype(int).isin(DISPLAY_SEQ_NAMES)].copy()
seq_names = [int(n) for n in val_feat["name"].values]
n_val = len(val_feat)
n_ref = len(ref_fact)

# Factor panels
panels = [
    (T_PANEL_TITLE, ref_fact["T_Factor"], val_feat["T_pred"], "T"),
    (M_PANEL_TITLE, ref_fact["M_Factor"], val_feat["M_pred"], "M"),
]
N = len(panels)

# Colors
C_TRAIN     = "#C9DAE7"
C_TRAIN_BOX = "#7FA3C2"
C_MEDIAN    = "#2C3E50"
C_INSIDE    = "#4A90A4"
C_OUTSIDE   = "#C0392B"
C_FACTOR_BG = "#FFF8E7"
C_TITLE_T   = "#2C3E50"
C_TITLE_M   = "#7B241C"

# Layout
fig_w = 5
fig_h = 10
fig, axes = plt.subplots(1, N, figsize=(fig_w, fig_h), sharey=False,
                         gridspec_kw={"wspace": 0.42, "width_ratios": [1, 1]})
fig.subplots_adjust(left=0.18, right=0.97, top=0.86, bottom=0.08)

for i, (ax, (label, train_s, val_s, grp)) in enumerate(zip(axes, panels)):
    train_data = train_s.values.astype(float)
    val_data   = val_s.values.astype(float)
    t_min, t_max = train_data.min(), train_data.max()

    ax.set_facecolor("white")
    ax.set_box_aspect(PANEL_BOX_ASPECT)

    vp = ax.violinplot(train_data, positions=[0], vert=True,
                       showmeans=False, showmedians=False,
                       showextrema=False, widths=0.7)
    for body in vp["bodies"]:
        body.set_facecolor(C_TRAIN)
        body.set_edgecolor(C_TRAIN_BOX)
        body.set_linewidth(0.5)
        body.set_alpha(0.85)

    ax.boxplot(train_data, positions=[0], widths=0.1,
               patch_artist=True,
               boxprops=dict(facecolor="white", edgecolor=C_TRAIN_BOX,
                             linewidth=0.5, alpha=0.9),
               whiskerprops=dict(color=C_TRAIN_BOX, linewidth=0.5),
               capprops=dict(color=C_TRAIN_BOX, linewidth=0.5),
               medianprops=dict(color=C_MEDIAN, linewidth=0.8),
               flierprops=dict(marker="", markersize=0))

    ax.axhline(y=t_min, xmin=0.12, xmax=0.88, color="#7FB37F",
               linewidth=0.8, linestyle="--", alpha=0.5)
    ax.axhline(y=t_max, xmin=0.12, xmax=0.88, color="#7FB37F",
               linewidth=0.8, linestyle="--", alpha=0.5)

    x_offsets = np.zeros(len(val_data))
    for j, (v, sname) in enumerate(zip(val_data, seq_names)):
        is_outside = (v < t_min) or (v > t_max)
        color  = C_OUTSIDE if is_outside else C_INSIDE
        marker = "D" if is_outside else "o"
        size   = 100
        zorder = 10 if is_outside else 6
        ec     = C_OUTSIDE if is_outside else "white"
        lw     = 1.0 if is_outside else 0.6
        x = x_offsets[j]

        ax.scatter(x, v, c=color, s=size, marker=marker, zorder=zorder,
                   edgecolors=ec, linewidths=lw, clip_on=False)

        label_color = C_OUTSIDE if is_outside else C_INSIDE
        if j % 2 == 0:
            ax.annotate(str(sname), xy=(x, v), xytext=(6, 0),
                        textcoords="offset points", fontsize=16,
                        color=label_color, fontweight="bold",
                        va="center", ha="left")
        else:
            ax.annotate(str(sname), xy=(x, v), xytext=(-6, 0),
                        textcoords="offset points", fontsize=16,
                        color=label_color, fontweight="bold",
                        va="center", ha="right")

    n_out = int(np.sum((val_data < t_min) | (val_data > t_max)))
    n_in = n_val - n_out
    ax.set_xlim(-0.7, 0.7)

    title_color = C_TITLE_M if grp == "M" else C_TITLE_T
    ax.set_title(label, fontsize=20, color=title_color, pad=20, loc="center")

    ax.set_xticks([])
    ax.tick_params(axis="y", direction="in", labelsize=20, pad=10)
    ax.tick_params(axis="x", direction="in", labelsize=20, pad=10)
    for spine in ax.spines.values():
        spine.set_linewidth(0.5)

fig.canvas.draw()

fig.text(0.035, 0.52, "Value", fontsize=20,
         ha="left", va="center", rotation=90)

OUT_PREFIX.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(f"{OUT_PREFIX}.svg", facecolor="white", edgecolor="none")
print(f"Saved {OUT_PREFIX.name}.svg")