"""Sweep the feedback mechanism: treatment dependence (pi slope) against efficacy (q).

Two things are measured on the grid. The false-alarm behaviour of L3, which reads observed
calibration, and the size of the untreated sample that L4 needs. The point is that both degrade
as the model's influence grows, and they degrade together.

No true harm is injected anywhere on this grid: Y(0) is untouched, so every alarm is by
definition a false one and every counterfactual AUROC is identical.
"""
from __future__ import annotations

import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")

from analysis import data as D  # noqa: E402
import run_ladder_l3_band as L3  # noqa: E402
import run_ladder_feedback as FB  # noqa: E402

OUT = os.path.join(HERE, "out")

os.makedirs(OUT, exist_ok=True)
REPS = 30
STREAM = 800
SLOPES = (0.2, 0.6, 1.2, 1.8)
QS = (0.3, 0.5, 0.7, 0.9)
INTERCEPT = 0.20


def main():
    t0 = time.time()
    rng = np.random.default_rng(11)
    df = D.load_hourly()
    ctrl = df[df.role == "control"].copy()
    subj = ctrl.subject_id.unique().copy()
    rng.shuffle(subj)
    half = len(subj) // 2
    fit = ctrl[ctrl.subject_id.isin(set(subj[:half]))]
    mon = ctrl[ctrl.subject_id.isin(set(subj[half:]))]
    tf, tm = L3.patient_table(fit), L3.patient_table(mon)

    ref = FB.simulate(tf, FB.PI_REF, rng)
    g3 = L3.fit_curve(ref.y_pred.to_numpy(), ref.y_true.to_numpy())
    g4 = L3.fit_curve(ref.loc[ref.A == 0, "y_pred"].to_numpy(),
                      ref.loc[ref.A == 0, "y_true"].to_numpy())
    cf_truth = float(roc_auc_score(tm.y_true.to_numpy(int), tm.y_pred.to_numpy(float)))
    print(f"counterfactual AUROC is {cf_truth:.3f} in every cell of this grid\n", flush=True)

    rows = []
    for slope in SLOPES:
        for q in QS:
            d = FB.simulate(tm, (INTERCEPT, slope), rng, prevent=q)
            r3, _ = FB.run_rung(d, g3, rng, reps=REPS)
            r4, _ = FB.run_rung(d, g4, rng, reps=REPS, mask=(d.A == 0).to_numpy())
            a0 = int((d.A == 0).sum())
            rows.append({"slope": slope, "q": q,
                         "treated": float(d.A.mean()),
                         "untreated_n": a0,
                         "observed_rate": float(d.y_true.mean()),
                         "true_rate": float(d.y0.mean()),
                         "L3_alarm": r3, "L4_alarm": r4})
            r = rows[-1]
            print(f"  slope={slope:.1f} q={q:.1f}  treated={r['treated']:.2f} "
                  f"untreated={a0:3d}  obs={r['observed_rate']:.3f} "
                  f"(true {r['true_rate']:.3f})  L3={r3:.2f} L4={r4:.2f} "
                  f"[{time.time()-t0:.0f}s]", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "L_feedback_sweep.csv"), index=False)
    print("\nL3 false-alarm surface")
    print(out.pivot(index="slope", columns="q", values="L3_alarm").round(2).to_string())
    print("\nuntreated sample")
    print(out.pivot(index="slope", columns="q", values="untreated_n").to_string())
    print(f"\ntotal {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
