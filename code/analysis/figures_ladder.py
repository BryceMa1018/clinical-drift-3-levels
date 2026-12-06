"""Stage-1 figures for the monitoring ladder: L3 power curve and the blind-spot matrix."""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "figure.dpi": 150,
})
INK = "#1a1a1a"
RED = "#c53030"
GREY = "#8a8a8a"


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("wrote", name)


def panel_a(ax):
    """power against stream length, one line per calibration shift"""
    df = pd.read_csv(os.path.join(OUT, "L3_power_curve.csv"))
    shifts = sorted(df["shift"].unique())
    cmap = plt.get_cmap("viridis")
    for i, s in enumerate(shifts):
        d = df[df["shift"] == s].sort_values("N")
        c = GREY if s == 0.0 else cmap(0.15 + 0.7 * i / max(1, len(shifts) - 1))
        label = "no drift" if s == 0.0 else f"shift {s:.2f}"
        ax.plot(d["N"], d["power"], marker="o", ms=4, lw=1.4, color=c, label=label)
    ax.axhline(0.05, color=RED, lw=1.0, ls=":")
    ax.text(210, 0.068, r"$\alpha=0.05$", color=RED, fontsize=8)
    ax.set_xlabel("patients in the stream")
    ax.set_ylabel("probability of alarm")
    ax.set_ylim(-0.03, 1.03)
    ax.set_title("A  How much data L3 needs", loc="left", fontsize=9.5, color=INK)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")


def panel_b(ax):
    """the blind-spot matrix: three monitors across six scenarios"""
    d = pd.read_csv(os.path.join(OUT, "L_ladder_matrix_ci.csv"), index_col=0)
    d = d.sort_values("d_auroc")
    cols = ["L1_input", "L2_score", "L3_calibration"]
    labels = ["L1 input", "L2 score", "L3 calibration"]
    M = d[cols].to_numpy(float)
    ax.imshow(M, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(labels, fontsize=8, rotation=20, ha="right")
    names = [f"{n}   ({a:+.3f} / {p:+.3f})"
             for n, a, p in zip(d.index, d["d_auroc"], d["d_auprc"])]
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels(names, fontsize=7.6)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if v > 0.55 else INK)
    ax.set_xticks(np.arange(-0.5, len(cols), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(d), 1), minor=True)
    ax.grid(which="minor", color="white", lw=1.2)
    ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("B  Alarm rate by rung   (AUROC / AUPRC change)", loc="left",
                 fontsize=9.5, color=INK)


def main():
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0),
                             gridspec_kw={"width_ratios": [1.0, 1.15]})
    panel_a(axes[0])
    panel_b(axes[1])
    fig.tight_layout(w_pad=2.0)
    save(fig, "figl_stage1")


if __name__ == "__main__":
    main()
