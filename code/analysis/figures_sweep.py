"""Feedback sweep figures: false-alarm surface, support collapse, and the illusion."""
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
    "font.size": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "figure.dpi": 150,
})
INK = "#1a1a1a"
RED = "#c53030"
GREEN = "#2f855a"
GREY = "#8a8a8a"


def main():
    sw = pd.read_csv(os.path.join(OUT, "L_feedback_sweep.csv"))
    po = pd.read_csv(os.path.join(OUT, "L_feedback_positivity.csv"))

    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.7))

    # A: L3 false-alarm surface
    ax = axes[0]
    piv = sw.pivot(index="slope", columns="q", values="L3_alarm")
    piv = piv.sort_index(ascending=True)
    im = ax.imshow(piv.to_numpy(), cmap="Reds", vmin=0, vmax=1, aspect="auto",
                   origin="lower")
    ax.set_xticks(range(len(piv.columns)))
    ax.set_xticklabels([f"{c:g}" for c in piv.columns])
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels([f"{i:g}" for i in piv.index])
    ax.set_xlabel("treatment efficacy $q$")
    ax.set_ylabel(r"trust slope $\beta$")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.to_numpy()[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if v > 0.55 else INK)
    ax.set_title("A  L3 false alarms, no true harm", loc="left", fontsize=9, color=INK)

    # B: untreated support in the top tercile
    ax = axes[1]
    ax.bar(po.slope.astype(str), po.untreated_top, color=GREY, width=0.55)
    for x, v in zip(range(len(po)), po.untreated_top):
        ax.text(x, v + 2, str(int(v)), ha="center", fontsize=7.5)
    ax.set_xlabel(r"trust slope $\beta$")
    ax.set_ylabel("untreated, top tercile")
    ax.set_title("B  The support collapses", loc="left", fontsize=9, color=INK)

    # C: the illusion
    ax = axes[2]
    x = np.arange(len(po))
    ax.plot(x, po.true_top, marker="o", ms=4, lw=1.5, color=GREEN,
            label="counterfactual truth")
    ax.plot(x, po.observed_top, marker="s", ms=4, lw=1.5, color=RED,
            label="observed")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{v:g}" for v in po.slope])
    ax.set_xlabel(r"trust slope $\beta$")
    ax.set_ylabel("event rate, top tercile")
    ax.legend(frameon=False, fontsize=7.5)
    ax.set_ylim(0, 0.26)
    ax.set_title("C  ...and the model looks broken", loc="left", fontsize=9, color=INK)

    fig.tight_layout(w_pad=1.8)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"figl_sweep.{ext}"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("wrote figl_sweep")


if __name__ == "__main__":
    main()
