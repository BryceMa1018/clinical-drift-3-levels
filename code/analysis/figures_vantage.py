"""Cartoon figure for paper 3: the deployment as a loop, four stages, four vantage points.

Drawn at a physical size that stays legible when the paper scales it to \\textwidth: the bubbles
carry three short lines and the caption carries the detail.

Distinct from Figure 1, which is a left-to-right pipeline: here the cycle carries the argument, and
the feedback is the fourth edge rather than an extra arc.
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Wedge
import numpy as np

OUT = r"D:\drift_monitoring\paper3_ladder\results\figures"

INK = "#23272e"
SOFT = "#6b7480"
PAPER = "#ffffff"
COL = {"L1": "#2b6cb0", "L2": "#2f855a", "L3": "#b7791f", "L4": "#c53030"}
RING = "#e2e5e9"
NODE = "#eef1f4"

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
                     "font.size": 8})

R = 2.7
S = 1.34


def pol(r, deg):
    t = np.radians(deg)
    return r * np.cos(t), r * np.sin(t)


def arc_arrow(ax, r, a1, a2, color, lw=1.6, z=2):
    a = np.radians(np.linspace(a1, a2, 90))
    x, y = r * np.cos(a), r * np.sin(a)
    ax.plot(x, y, color=color, lw=lw, zorder=z, solid_capstyle="round")
    ax.annotate("", xy=(x[-1], y[-1]), xytext=(x[-5], y[-5]),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                                mutation_scale=12, shrinkA=0, shrinkB=0), zorder=z + 1)


def rrect(ax, x, y, w, h, fc, ec=INK, lw=1.1, rad=0.10, z=5, ls="-"):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle=f"round,pad=0,rounding_size={rad}",
                                fc=fc, ec=ec, lw=lw, zorder=z, linestyle=ls))


def scene_ward(ax, x, y, c, s=S):
    rrect(ax, x - 0.10 * s, y - 0.30 * s, 2.25 * s, 0.34 * s, "#dfe7ef", lw=1.0, rad=0.12 * s)
    for dx in (-1.02, 0.86):
        ax.plot([x + dx * s, x + dx * s], [y - 0.30 * s, y - 0.64 * s], color=INK, lw=1.0, zorder=5)
    rrect(ax, x - 1.12 * s, y + 0.12 * s, 0.18 * s, 0.88 * s, "#dfe7ef", lw=1.0, rad=0.07 * s)
    rrect(ax, x - 0.72 * s, y + 0.03 * s, 0.52 * s, 0.20 * s, PAPER, lw=0.9, rad=0.08 * s)
    ax.add_patch(Circle((x - 0.60 * s, y + 0.26 * s), 0.17 * s, fc=PAPER, ec=INK, lw=0.9, zorder=6))
    ax.add_patch(Polygon([(x - 0.38 * s, y - 0.13 * s), (x + 0.98 * s, y - 0.13 * s),
                          (x + 0.98 * s, y + 0.15 * s), (x - 0.38 * s, y + 0.15 * s)],
                         closed=True, fc=c, alpha=0.30, ec=INK, lw=0.9, zorder=6))
    ax.plot([x + 1.18 * s, x + 1.18 * s], [y - 0.56 * s, y + 0.74 * s], color=SOFT, lw=1.0, zorder=5)
    rrect(ax, x + 1.18 * s, y + 0.64 * s, 0.26 * s, 0.36 * s, c, lw=0.8, rad=0.06 * s, z=6)
    ax.plot([x + 0.98 * s, x + 1.18 * s], [y + 0.88 * s, y + 0.74 * s], color=SOFT, lw=0.9, zorder=5)


def scene_screen(ax, x, y, c, s=S):
    rrect(ax, x, y + 0.42 * s, 1.70 * s, 1.12 * s, "#e9edf2", lw=1.1, rad=0.10 * s)
    rrect(ax, x, y + 0.42 * s, 1.48 * s, 0.90 * s, PAPER, ec=SOFT, lw=0.8, rad=0.06 * s, z=6)
    ax.add_patch(Wedge((x, y + 0.18 * s), 0.46 * s, 0, 180, width=0.13 * s, fc="#e9edf2",
                       ec=INK, lw=0.8, zorder=7))
    ax.plot([x, x + 0.31 * s], [y + 0.18 * s, y + 0.47 * s], color=c, lw=1.6, zorder=8,
            solid_capstyle="round")
    ax.add_patch(Circle((x, y + 0.18 * s), 0.055 * s, fc=INK, zorder=8))
    for dx in (-0.28, 0.28):
        ax.plot([x + dx * s, x + dx * s], [y - 0.14 * s, y - 0.42 * s], color=SOFT, lw=1.0, zorder=5)
    rrect(ax, x, y - 0.50 * s, 0.92 * s, 0.15 * s, "#e9edf2", lw=0.9, rad=0.05 * s)
    rrect(ax, x, y - 0.84 * s, 1.36 * s, 0.17 * s, "#e9edf2", lw=0.9, rad=0.05 * s)


def scene_records(ax, x, y, c, s=S):
    rrect(ax, x - 0.22 * s, y + 0.06 * s, 1.16 * s, 1.54 * s, PAPER, lw=1.1, rad=0.10 * s)
    rrect(ax, x - 0.22 * s, y + 0.72 * s, 0.44 * s, 0.20 * s, c, lw=0.9, rad=0.05 * s, z=7)
    for i, dy in enumerate((0.34, 0.10, -0.14)):
        ax.plot([x - 0.60 * s, x + (0.16 - 0.18 * i) * s], [y + dy * s, y + dy * s],
                color=SOFT, lw=1.1, zorder=7, solid_capstyle="round")
    ax.add_patch(Circle((x + 0.74 * s, y - 0.54 * s), 0.32 * s, fc=PAPER, ec=c, lw=1.4, zorder=8))
    ax.plot([x + 0.74 * s, x + 0.74 * s], [y - 0.54 * s, y - 0.30 * s], color=c, lw=1.2, zorder=9)
    ax.plot([x + 0.74 * s, x + 0.90 * s], [y - 0.54 * s, y - 0.54 * s], color=c, lw=1.2, zorder=9)


def scene_fork(ax, x, y, c, s=S):
    ax.add_patch(Circle((x - 0.92 * s, y), 0.10 * s, fc=INK, zorder=6))
    ax.annotate("", xy=(x - 0.02 * s, y + 0.56 * s), xytext=(x - 0.84 * s, y + 0.08 * s),
                arrowprops=dict(arrowstyle="-|>", color=SOFT, lw=1.2, mutation_scale=9,
                                shrinkA=2, shrinkB=1), zorder=5)
    ax.annotate("", xy=(x - 0.02 * s, y - 0.56 * s), xytext=(x - 0.84 * s, y - 0.08 * s),
                arrowprops=dict(arrowstyle="-|>", color=c, lw=1.5, mutation_scale=9,
                                shrinkA=2, shrinkB=1), zorder=5)
    rrect(ax, x + 0.42 * s, y + 0.62 * s, 0.78 * s, 0.36 * s, "#e9edf2", ec=SOFT, lw=0.9,
          rad=0.06 * s, z=6)
    ax.text(x + 0.42 * s, y + 0.61 * s, "$A{=}1$", ha="center", va="center", fontsize=6.0,
            color=SOFT, zorder=7)
    rrect(ax, x + 0.42 * s, y - 0.62 * s, 0.78 * s, 0.36 * s, PAPER, ec=c, lw=1.3,
          rad=0.06 * s, z=6, ls=(0, (3, 2)))
    ax.text(x + 0.42 * s, y - 0.63 * s, "$A{=}0$", ha="center", va="center", fontsize=6.0,
            color=c, zorder=7)
    ax.add_patch(Circle((x + 0.42 * s, y - 0.62 * s), 0.52 * s, fc="none", ec=c, lw=1.6, zorder=8))
    ax.plot([x + 0.80 * s, x + 1.10 * s], [y - 0.96 * s, y - 1.24 * s], color=c, lw=1.6,
            zorder=8, solid_capstyle="round")


SCENES = {"L1": scene_ward, "L2": scene_screen, "L3": scene_records, "L4": scene_fork}


def bubble(ax, cx, cy, w, h, color, toward, title, sees, blind, cost, z=5):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                                boxstyle="round,pad=0.20,rounding_size=0.70",
                                fc=PAPER, ec=color, lw=1.5, zorder=z))
    dx, dy = toward[0] - cx, toward[1] - cy
    n = np.hypot(dx, dy)
    dx, dy = dx / n, dy / n
    ex, ey = cx + dx * (w / 2) * 0.92, cy + dy * (h / 2) * 0.92
    # a dotted guide to the scene, rather than a pointer that lands on the text
    gx = ex + dx * (0.55 * np.hypot(toward[0] - ex, toward[1] - ey))
    gy = ey + dy * (0.55 * np.hypot(toward[0] - ex, toward[1] - ey))
    ax.plot([ex, gx], [ey, gy], ls=(0, (2.2, 2.2)), color=color, lw=1.0,
            alpha=0.55, zorder=z + 0.1, solid_capstyle="round")

    ax.text(cx, cy + h / 2 - 0.42, title, ha="center", va="center", fontsize=9.3,
            color=color, fontweight="bold", zorder=z + 3)
    ax.text(cx, cy + 0.55, sees, ha="center", va="center", fontsize=8.4, color=INK,
            zorder=z + 3)
    ax.text(cx, cy - 0.20, blind, ha="center", va="center", fontsize=8.2, color=color,
            style="italic", zorder=z + 3)
    ax.text(cx, cy - 1.00, cost, ha="center", va="center", fontsize=7.3, color=SOFT,
            zorder=z + 3)


def main():
    fig, ax = plt.subplots(figsize=(8.6, 6.4))
    ax.set_xlim(-14.0, 14.0)
    ax.set_ylim(-10.4, 10.4)
    ax.set_aspect("equal")
    ax.axis("off")

    ax.add_patch(Circle((0, 0), R, fc="none", ec=RING, lw=9, zorder=1))

    edges = [(90, 0, "model", SOFT), (0, -90, "clinician", SOFT),
             (-90, -180, "treatment", SOFT), (-180, -270, "feedback", COL["L4"])]
    for a1, a2, lab, col in edges:
        arc_arrow(ax, R, a1 - 9, a2 + 9, col, lw=1.5 if col == SOFT else 1.8, z=2)
        lx, ly = pol(R + 0.40, (a1 + a2) / 2)
        ax.text(lx, ly, lab, ha="center", va="center", fontsize=7.6, color=col,
                style="italic" if lab == "feedback" else "normal",
                bbox=dict(boxstyle="round,pad=0.14", fc=PAPER, ec="none"), zorder=3)

    nodes = {"X": (90, "patient data", "X"), "R": (0, "risk score", "R"),
             "A": (-90, "decision", "A"), "Y": (-180, "outcome", "Y")}
    for key, (ang, label, sym) in nodes.items():
        x, y = pol(R, ang)
        ax.add_patch(Circle((x, y), 0.56, fc=NODE, ec=INK, lw=1.4, zorder=9))
        ax.text(x, y - 0.03, f"${sym}$", ha="center", va="center", fontsize=9.0,
                color=INK, zorder=10)
        lx, ly = pol(R + 0.78, ang)
        ha = {90: "center", 0: "left", -90: "center", -180: "right"}[ang]
        va = {90: "bottom", 0: "center", -90: "top", -180: "center"}[ang]
        ax.text(lx, ly, label, ha=ha, va=va, fontsize=7.8, color=INK, zorder=10,
                bbox=dict(boxstyle="round,pad=0.14", fc=PAPER, ec="none"))

    ax.text(0, 0.40, "the deployment", ha="center", va="center", fontsize=9.6,
            color=SOFT, fontweight="bold", zorder=3)
    ax.text(0, -0.04, "is a loop,", ha="center", va="center", fontsize=8.2,
            color=SOFT, style="italic", zorder=3)
    ax.text(0, -0.48, "not a line", ha="center", va="center", fontsize=8.2,
            color=SOFT, style="italic", zorder=3)

    specs = [
        ("L1", 52, (9.90, 7.60), 7.9, "L1 · inputs",
         "sees the covariates, hour by hour", "blind to the model's behaviour",
         "needs no labels at all"),
        ("L2", 308, (9.90, -7.60), 7.9, "L2 · outputs",
         "sees the scores the model emits", "blind to whether they are right",
         "needs the model, but no labels"),
        ("L3", 232, (-9.90, -7.60), 7.9, "L3 · observed calibration",
         "sees scores against outcomes", "blind to what clinicians do",
         "needs labels, which arrive late"),
        ("L4", 128, (-9.90, 7.60), 7.9, "L4 · counterfactual",
         "sees the outcome among the untreated", "blind where few are untreated",
         "needs labels and treatment"),
    ]
    for lv, ang, (bx, by), bw, title, sees, blind, cost in specs:
        sx, sy = pol(R + 2.30, ang)
        SCENES[lv](ax, sx, sy, COL[lv])
        bubble(ax, bx, by, bw, 3.40, COL[lv], (sx, sy), title, sees, blind, cost)

    fig.tight_layout(pad=0.05)
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"figl_vantage.{ext}"), bbox_inches="tight", dpi=400,
                    facecolor=PAPER)
    plt.close(fig)
    print("wrote figl_vantage")


if __name__ == "__main__":
    main()
