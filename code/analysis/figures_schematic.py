"""Schematic of the calibration monitor: the band and the accumulated evidence.

Drawn rather than computed; the numbers live in the tables.
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "font.size": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.9,
    "figure.dpi": 150,
})
INK = "#1a1a1a"
RED = "#c53030"
BLUE = "#2b6cb0"


def panel_a(ax):
    r = np.linspace(0.05, 1.0, 200)
    g = 0.15 + 0.95 * r ** 1.6
    c = 0.07
    ax.fill_between(r, g - c, g + c, color="0.82", lw=0, zorder=1)
    ax.plot(r, g, color=INK, lw=1.3, zorder=3)

    dip = np.clip(r - 0.62, 0, None) * 1.05
    cur = g - dip
    ax.plot(r, cur, color=RED, lw=1.3, ls=(0, (4, 2)), zorder=4)

    ax.annotate("", xy=(0.34, g[np.searchsorted(r, 0.34)] + c),
                xytext=(0.34, g[np.searchsorted(r, 0.34)] - c),
                arrowprops=dict(arrowstyle="<->", color="0.35", lw=0.8))
    ax.text(0.30, g[np.searchsorted(r, 0.34)], r"$2c$", ha="right", va="center",
            fontsize=8, color="0.35")

    ax.text(0.52, g[np.searchsorted(r, 0.52)] + c + 0.05, r"$g_{\mathrm{ref}}(r)$",
            fontsize=8.5, color=INK)
    ax.text(0.80, cur[np.searchsorted(r, 0.80)] - 0.12, r"$g_{\mathrm{cur}}(r)$",
            fontsize=8.5, color=RED)

    k = 0.88
    ax.plot([k], [cur[np.searchsorted(r, k)]], "o", ms=3.2, color=RED, zorder=5)
    ax.annotate(r"$g_{\mathrm{cur}}<g_{\mathrm{ref}}-c$",
                xy=(k, cur[np.searchsorted(r, k)]),
                xytext=(0.60, 0.30), fontsize=7.6, color=RED,
                arrowprops=dict(arrowstyle="-", color=RED, lw=0.7,
                                connectionstyle="arc3,rad=0.2"))

    ax.set_xlabel(r"predicted risk $r$", labelpad=2)
    ax.set_ylabel("event rate", labelpad=2)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.30)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("A  the tolerance band", loc="left", fontsize=9, color=INK)


def panel_b(ax):
    t = np.arange(0, 41)
    rng = np.random.default_rng(3)
    inc = np.r_[np.full(20, 0.012), np.linspace(0.02, 0.42, 21)]
    noise = rng.normal(0, 0.035, t.size)
    logM = np.cumsum(inc + noise)
    logM = logM - logM[0]
    thr = np.log(20.0)

    ax.axhline(thr, color="0.45", lw=0.9, ls=(0, (3, 2)))
    ax.text(1.0, thr + 0.14, r"$1/\alpha$", fontsize=8.5, color="0.35")

    ax.plot(t, logM, color=BLUE, lw=1.3)
    k = int(np.argmax(logM > thr)) if (logM > thr).any() else t.size - 1
    ax.plot([t[k]], [logM[k]], "o", ms=3.4, color=RED, zorder=5)
    ax.annotate("alarm", xy=(t[k], logM[k]), xytext=(t[k] + 1.5, thr - 0.75),
                fontsize=7.8, color=RED,
                arrowprops=dict(arrowstyle="-", color=RED, lw=0.7))

    ax.set_xlabel("looks", labelpad=2)
    ax.set_ylabel(r"$\log M_t$", labelpad=2)
    ax.set_xlim(0, 41)
    ax.set_ylim(-0.35, thr + 0.9)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("B  the accumulated evidence", loc="left", fontsize=9, color=INK)


def main():
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5))
    panel_a(axes[0])
    panel_b(axes[1])
    fig.tight_layout(w_pad=2.6)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"figs_monitor.{ext}"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("wrote figs_monitor")


if __name__ == "__main__":
    main()
