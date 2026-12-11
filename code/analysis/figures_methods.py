"""Figure for paper 3: each level of the ladder and the detector that belongs to it.

Drawn to sit beside the methods table, so it carries only two things per row --- what the level
reads and which detector is the natural one --- and leaves the requirements to the table. Rounded
shapes and a soft palette keep it from reading as a second table.

The level colours are the ones used in the cycle figure (blue, green, amber, red). The card tint
carries the method family instead: pale blue for the two distributional levels, pale amber for the
two calibration levels.

Writes ``results/figures/figl_methods.pdf``.
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
import numpy as np

OUT = r"D:\drift_monitoring\paper3_ladder\results\figures"

INK = "#23272e"
SOFT = "#6b7480"
COL = {"L1": "#2b6cb0", "L2": "#2f855a", "L3": "#b7791f", "L4": "#c53030"}
TINT = {"L1": "#eaf2fb", "L2": "#eaf2fb", "L3": "#fdf3e3", "L4": "#fdf3e3"}
EDGE = {"L1": "#c3d9f0", "L2": "#c3d9f0", "L3": "#eed7b4", "L4": "#eed7b4"}

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
                     "font.size": 8})

YS = [6.95, 5.15, 3.35, 1.55]
ROWS = [
    ("L1", "reads the covariates $X$",
     "functional MMD on the trajectory, CUSUM",
     "exact permutation null   ·   needs covariates"),
    ("L2", "reads the scores $R$",
     "the same kernel on the risk trajectory",
     "exact permutation null   ·   needs the model"),
    ("L3", "reads the pair $(R,Y)$",
     "calibration band martingale",
     "Ville bound, anytime valid   ·   needs labels"),
    ("L4", "the pair, untreated only",
     "the same band, untreated patients only",
     "Ville bound, anytime valid   ·   needs labels and treatment"),
]


def soften(ax, x, y, w, h, fc, ec, pad=0.0, round_size=0.30, z=3):
    """a rounded card with a faint shadow under it"""
    shadow = FancyBboxPatch((x - w / 2 + 0.07, y - h / 2 - 0.07), w, h,
                            boxstyle=f"round,pad={pad},rounding_size={round_size}",
                            fc="#000000", ec="none", alpha=0.06, zorder=z - 1)
    ax.add_patch(shadow)
    card = FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                          boxstyle=f"round,pad={pad},rounding_size={round_size}",
                          fc=fc, ec=ec, lw=1.1, zorder=z)
    ax.add_patch(card)
    return card


def main():
    fig, ax = plt.subplots(figsize=(8.4, 4.75))
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0, 8.6)
    ax.axis("off")

    # ---- the vertical note on the left
    ax.add_patch(FancyArrowPatch((0.30, YS[3]), (0.30, YS[0]),
                                 arrowstyle="-|>", mutation_scale=13,
                                 lw=1.2, color=SOFT, zorder=2))
    ax.text(0.06, (YS[0] + YS[3]) / 2, "up the ladder: more validity, more to acquire",
            rotation=90, ha="center", va="center", fontsize=7.2, color=SOFT,
            style="italic")

    for (key, reads, method, need), y in zip(ROWS, YS):
        c = COL[key]
        # ---- the level, as a rounded pill
        soften(ax, 2.15, y, 3.05, 1.02, fc="#ffffff", ec=EDGE[key], round_size=0.42)
        ax.add_patch(Circle((1.14, y), 0.36, fc=c, ec="none", alpha=0.13, zorder=5))
        ax.text(1.14, y, key, ha="center", va="center", fontsize=8.6,
                color=c, fontweight="bold", zorder=6)
        ax.text(1.64, y, reads, ha="left", va="center", fontsize=7.6, color=INK, zorder=6)

        # ---- the detector, as a card
        soften(ax, 8.00, y, 6.20, 1.18, fc=TINT[key], ec=EDGE[key], round_size=0.34)
        ax.text(5.02, y + 0.22, method, ha="left", va="center", fontsize=8.2,
                color=INK, fontweight="bold", zorder=6)
        ax.text(5.02, y - 0.27, need, ha="left", va="center", fontsize=6.9,
                color=SOFT, zorder=6)

        # ---- the link between them
        x0, x1 = 3.74, 4.74
        t = np.linspace(0, 1, 60)
        xs = x0 + (x1 - x0) * t
        ys = y + 0.10 * np.sin(np.pi * t)
        ax.plot(xs, ys, color=c, lw=1.5, zorder=4, solid_capstyle="round", alpha=0.85)
        ax.add_patch(FancyArrowPatch((xs[-6], ys[-6]), (xs[-1], ys[-1]),
                                     arrowstyle="-|>", mutation_scale=10,
                                     lw=1.5, color=c, zorder=4))

    # ---- the two families, named once at the foot
    for x, tint, edge, label in (
            (2.55, TINT["L1"], EDGE["L1"], "distributional distance"),
            (6.95, TINT["L3"], EDGE["L3"], "calibration monitor")):
        ax.add_patch(FancyBboxPatch((x, 0.34), 0.34, 0.30,
                                    boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=tint, ec=edge, lw=1.0, zorder=3))
        ax.text(x + 0.46, 0.49, label, ha="left", va="center",
                fontsize=6.9, color=SOFT, zorder=3)

    fig.subplots_adjust(0, 0, 1, 1)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "figl_methods.pdf")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.04)
    print("wrote", path)


if __name__ == "__main__":
    main()
