"""The feedback axis in detail: strata table and the two-panel figure."""
from __future__ import annotations

import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")

from analysis import data as D  # noqa: E402
import run_ladder_l3_band as L3  # noqa: E402
import run_ladder_feedback as FB  # noqa: E402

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
BLUE = "#2b6cb0"
RED = "#c53030"
GREY = "#8a8a8a"
GREEN = "#2f855a"


def strata():
    rng = np.random.default_rng(11)
    df = D.load_hourly()
    ctrl = df[df.role == "control"].copy()
    subj = ctrl.subject_id.unique().copy()
    rng.shuffle(subj)
    half = len(subj) // 2
    fit = ctrl[ctrl.subject_id.isin(set(subj[:half]))]
    mon = ctrl[ctrl.subject_id.isin(set(subj[half:]))]
    tf, tm = L3.patient_table(fit), L3.patient_table(mon)

    # all three worlds use the same monitoring cohort, so the strata are comparable
    ref = FB.simulate(tm, FB.PI_REF, rng)     # treatment rule as it was before deployment
    fbk = FB.simulate(tm, FB.PI_MON, rng)     # treatment rule as it is after deployment

    q = np.quantile(tm.y_pred.to_numpy(float), [0.0, 1 / 3, 2 / 3, 1.0])
    q[0], q[-1] = q[0] - 1e-9, q[-1] + 1e-9
    labels = [f"{a:.2f}-{b:.2f}" for a, b in zip(q[:-1], q[1:])]
    rows = []
    for lab, lo, hi in zip(labels, q[:-1], q[1:]):
        m = ((ref.y_pred >= lo) & (ref.y_pred < hi)).to_numpy()
        if m.sum() == 0:
            continue
        for name, d in (("before", ref), ("after", fbk)):
            rows.append({"stratum": lab, "arm": name, "n": int(m.sum()),
                         "treated": float(d.A[m].mean()),
                         "untreated_n": int((d.A[m] == 0).sum()),
                         "observed": float(d.y_true[m].mean()),
                         "counterfactual": float(d.y0[m].mean())})
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, "L_feedback_strata.csv"), index=False)
    return t


def figure(t):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9))
    labs = t.stratum.unique()
    x = np.arange(len(labs))
    w = 0.26

    ax = axes[0]
    for i, (arm, col, off) in enumerate((("before", GREY, -w * 1.1), ("after", RED, 0.0),
                                         ("truth", GREEN, w * 1.1))):
        if arm == "truth":
            v = [t[(t.stratum == s) & (t.arm == "before")].counterfactual.iloc[0] for s in labs]
        else:
            v = [t[(t.stratum == s) & (t.arm == arm)].observed.iloc[0] for s in labs]
        ax.bar(x + off, v, width=w, color=col, label=arm)
    ax.set_xticks(x)
    ax.set_xticklabels(labs, fontsize=8)
    ax.set_xlabel("predicted risk (raw score)")
    ax.set_ylabel("event rate")
    ax.legend(frameon=False, fontsize=7.5)
    ax.set_title("A  Feedback moves the observed rate, not the truth", loc="left",
                 fontsize=9.5, color=INK)

    ax = axes[1]
    for arm, col, off in (("before", GREY, -w / 2), ("after", RED, w / 2)):
        v = [t[(t.stratum == s) & (t.arm == arm)].untreated_n.iloc[0] for s in labs]
        ax.bar(x + off, v, width=w, color=col, label=arm)
        for xi, vi in zip(x + off, v):
            ax.text(xi, vi + 2, str(vi), ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(labs, fontsize=8)
    ax.set_xlabel("predicted risk (raw score)")
    ax.set_ylabel("untreated patients")
    ax.set_ylim(0, 330)
    ax.text(0.02, 0.96, "grey = before, red = after", transform=ax.transAxes,
            fontsize=7.5, color=INK, va="top")
    ax.set_title("B  ...and starves the rung that reads it", loc="left",
                 fontsize=9.5, color=INK)

    fig.tight_layout(w_pad=2.0)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"figl_feedback.{ext}"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("wrote figl_feedback")


if __name__ == "__main__":
    t = strata()
    print(t.round(3).to_string(index=False))
    figure(t)
