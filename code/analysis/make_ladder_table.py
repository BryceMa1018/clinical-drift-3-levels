"""Final stage-1 table: eight scenarios, three rungs, Wilson intervals.

Every cell is now estimated from 100 independent streams, so the intervals are comparable across
rows. The interval treats streams as independent draws, which overstates precision somewhat ---
the streams share a patient pool --- and should be read as a lower bound on the uncertainty.
"""
from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")

from analysis import data as D  # noqa: E402
import run_ladder_l3_band as L3  # noqa: E402
import run_ladder_axes as AX  # noqa: E402

OUT = os.path.join(HERE, "out")

os.makedirs(OUT, exist_ok=True)
N = 100


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 1.0
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def perf(frame):
    tab = L3.patient_table(frame)
    y = tab.y_true.to_numpy(int)
    r = tab.y_pred.to_numpy(float)
    return {"auroc": float(roc_auc_score(y, r)), "auprc": float(average_precision_score(y, r))}


def main():
    rng = np.random.default_rng(11)
    df = D.load_hourly()
    ctrl = df[df.role == "control"].copy()
    subj = ctrl.subject_id.unique().copy()
    rng.shuffle(subj)
    half = len(subj) // 2
    mon = ctrl[ctrl.subject_id.isin(set(subj[half:]))]
    pool_ids = mon.subject_id.unique().copy()
    rng.shuffle(pool_ids)
    pool = mon[mon.subject_id.isin(set(pool_ids[:600]))]
    base = perf(pool)

    harm = {"null (control)": None,
            "2017-19": perf(df[df.role == "test1"]),
            "2020-22": perf(df[df.role == "test2"])}
    for kind, level, tag in (("temp_fahrenheit", 0.0, "temp -> F"),
                             ("gcs_default", 0.5, "GCS 50%"),
                             ("chart_delay", 0.0, "chart delay 6h")):
        harm[tag] = perf(AX.L3.rescore(AX.L3.perturb(pool, kind, level, rng)))
    harm["label process"] = perf(AX.label_process_shift(pool, rng))
    harm["score x1.5"] = perf(AX.score_transform(pool))

    l12 = pd.read_csv(os.path.join(OUT, "L12_ladder.csv"))
    piv = l12.pivot(index="scenario", columns="channel", values="alarm_rate")
    l3 = pd.read_csv(os.path.join(OUT, "L3_band.csv")).set_index("scenario")["alarm_rate"]
    ax = pd.read_csv(os.path.join(OUT, "L_axes.csv")).set_index("scenario")

    rows = []
    for name in harm:
        if name == "null (control)":
            d_a, d_p = 0.0, 0.0
        else:
            d_a = harm[name]["auroc"] - base["auroc"]
            d_p = harm[name]["auprc"] - base["auprc"]
        cells = {}
        for mon, src in (("L1_input", "l1"), ("L2_score", "l2"), ("L3_calibration", "l3")):
            if name in ("label process", "score x1.5"):
                col = {"L1_input": "L1 input", "L2_score": "L2 score",
                       "L3_calibration": "L3 cal"}[mon]
                rate = float(ax.loc[name, col])
            elif mon == "L3_calibration":
                rate = float(l3.get(name, np.nan))
            else:
                rate = float(piv[{"L1_input": "L1 input", "L2_score": "L2 score"}[mon]]
                             .get(name, np.nan))
            k = int(round(rate * N))
            lo, hi = wilson(k, N)
            cells[mon] = rate
            cells[mon + "_k"] = k
            cells[mon + "_lo"] = lo
            cells[mon + "_hi"] = hi
        rows.append({"scenario": name, "d_auroc": d_a, "d_auprc": d_p, **cells})

    t = pd.DataFrame(rows)
    order = ["null (control)", "temp -> F", "chart delay 6h", "score x1.5",
             "label process", "2017-19", "GCS 50%", "2020-22"]
    t = t.set_index("scenario").reindex([o for o in order if o in set(t.scenario)])
    t.to_csv(os.path.join(OUT, "L_ladder_matrix_ci.csv"))

    show = pd.DataFrame(index=t.index)
    show["d_auroc"] = t.d_auroc.round(3)
    show["d_auprc"] = t.d_auprc.round(3)
    for mon, lab in (("L1_input", "L1"), ("L2_score", "L2"), ("L3_calibration", "L3")):
        show[lab] = [f"{r[mon]:.2f} [{r[mon+'_lo']:.2f},{r[mon+'_hi']:.2f}]"
                     for _, r in t.iterrows()]
    print(show.to_string())
    show.to_csv(os.path.join(OUT, "L_ladder_table.txt"), sep="\t")


if __name__ == "__main__":
    main()
