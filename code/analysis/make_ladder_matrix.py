"""Assemble the eight-scenario ladder matrix: three monitors, two harm metrics."""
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
def perf(frame):
    tab = L3.patient_table(frame)
    y = tab.y_true.to_numpy(int)
    r = tab.y_pred.to_numpy(float)
    return {"auroc": float(roc_auc_score(y, r)),
            "auprc": float(average_precision_score(y, r))}


def main():
    rng = np.random.default_rng(11)
    df = D.load_hourly()
    ctrl = df[df.role == "control"].copy()
    subj = ctrl.subject_id.unique().copy()
    rng.shuffle(subj)
    half = len(subj) // 2
    fit_ids = set(subj[:half])
    fit = ctrl[ctrl.subject_id.isin(fit_ids)]
    mon = ctrl[ctrl.subject_id.isin(set(subj[half:]))]

    pool_ids = mon.subject_id.unique().copy()
    rng.shuffle(pool_ids)
    pool = mon[mon.subject_id.isin(set(pool_ids[:600]))]
    base = perf(pool)

    harm = {"null (control)": {"auroc": perf(mon)["auroc"],
                               "auprc": perf(mon)["auprc"]},
            "2017-19": perf(df[df.role == "test1"]),
            "2020-22": perf(df[df.role == "test2"])}
    for kind, level, tag in (("temp_fahrenheit", 0.0, "temp -> F"),
                             ("gcs_default", 0.5, "GCS 50%"),
                             ("chart_delay", 0.0, "chart delay 6h")):
        harm[tag] = perf(AX.L3.rescore(AX.L3.perturb(pool, kind, level, rng))
                         if kind != "chart_delay" else
                         AX.L3.rescore(AX.L3.perturb(pool, kind, level, rng)))
        print("  scored", tag, flush=True)
    harm["label process"] = perf(AX.label_process_shift(pool, rng))
    harm["score x1.5"] = perf(AX.score_transform(pool))

    rows = []
    for name, m in harm.items():
        rows.append({"scenario": name, "auroc": m["auroc"], "auprc": m["auprc"]})
    h = pd.DataFrame(rows).set_index("scenario")
    h["d_auroc"] = h.auroc - base["auroc"]
    h["d_auprc"] = h.auprc - base["auprc"]

    l12 = pd.read_csv(os.path.join(OUT, "L12_ladder.csv"))
    piv = l12.pivot(index="scenario", columns="channel", values="alarm_rate")
    l3 = pd.read_csv(os.path.join(OUT, "L3_band.csv")).set_index("scenario")["alarm_rate"]
    ax = pd.read_csv(os.path.join(OUT, "L_axes.csv")).set_index("scenario")

    out = pd.DataFrame(index=h.index)
    out["d_auroc"] = h["d_auroc"]
    out["d_auprc"] = h["d_auprc"]
    out["L1_input"] = [piv["L1 input"].get(s, np.nan) for s in out.index]
    out["L2_score"] = [piv["L2 score"].get(s, np.nan) for s in out.index]
    out["L3_calibration"] = [l3.get(s, np.nan) for s in out.index]
    # the two constructed axes come from the axes run
    for s in ("label process", "score x1.5"):
        out.loc[s, "L1_input"] = ax.loc[s, "L1 input"]
        out.loc[s, "L2_score"] = ax.loc[s, "L2 score"]
        out.loc[s, "L3_calibration"] = ax.loc[s, "L3 cal"]

    order = ["null (control)", "temp -> F", "chart delay 6h", "score x1.5",
             "label process", "2017-19", "GCS 50%", "2020-22"]
    out = out.reindex([o for o in order if o in out.index])
    # the null is the baseline by definition
    out.loc["null (control)", ["d_auroc", "d_auprc"]] = 0.0
    out.to_csv(os.path.join(OUT, "L_ladder_matrix.csv"))
    print("\n" + out.round(3).to_string())


if __name__ == "__main__":
    main()
