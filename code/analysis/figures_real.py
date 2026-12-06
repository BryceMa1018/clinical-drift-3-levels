"""Real-data axis 4: the decomposition figure."""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)
FIG = os.path.join(HERE, "figures")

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
BLUE = "#2b6cb0"

# numbers from the bootstrap run
DEC = [("composition\n(more treated)", 0.0060, 0.0002, 0.0117, GREY),
       ("treated-rate\n(outcomes improved)", -0.0500, -0.0677, -0.0320, RED),
       ("untreated-rate\n(counterfactual)", -0.0042, -0.0094, 0.0014, GREEN)]


def main():
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9),
                             gridspec_kw={"width_ratios": [1.0, 1.0]})

    # A: the decomposition
    ax = axes[0]
    xs = np.arange(len(DEC))
    vals = [d[1] for d in DEC]
    err_lo = [d[1] - d[2] for d in DEC]
    err_hi = [d[3] - d[1] for d in DEC]
    ax.bar(xs, vals, color=[d[4] for d in DEC], width=0.6)
    ax.errorbar(xs, vals, yerr=[err_lo, err_hi], fmt="none", ecolor=INK, capsize=4, lw=1.0)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels([d[0] for d in DEC], fontsize=7.5)
    ax.set_ylabel(r"change in sepsis rate")
    ax.set_title("A  Where the observed drift comes from", loc="left", fontsize=9, color=INK)
    for x, v, hi in zip(xs, vals, err_hi):
        ax.text(x, v + hi + 0.004 if v > 0 else v - hi - 0.007, f"{v:+.3f}",
                ha="center", fontsize=7.5, color=INK)

    # B: observed against untreated across the three eras
    ax = axes[1]
    t = pd.read_csv(os.path.join(OUT, "real_treatment_by_era.csv"), index_col=0)
    t = t.loc[[r for r in ("control", "test1", "test2") if r in t.index]]
    x = np.arange(len(t))
    ax.plot(x, t.sepsis_all, marker="o", ms=4, lw=1.5, color=RED, label="observed")
    ax.plot(x, t.sepsis_untreated, marker="s", ms=4, lw=1.5, color=GREEN,
            label="untreated only")
    ax.set_xticks(x)
    ax.set_xticklabels(t.index, fontsize=8)
    ax.set_ylabel("sepsis rate")
    ax.set_ylim(0, max(t.sepsis_all) * 1.25)
    ax.legend(frameon=False, fontsize=7.5)
    ax.set_title("B  The observed rate moves, the untreated does not", loc="left",
                 fontsize=9, color=INK)

    fig.tight_layout(w_pad=2.0)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"figl_real.{ext}"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("wrote figl_real")


if __name__ == "__main__":
    main()
