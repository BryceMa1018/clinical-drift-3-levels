"""Patient-level bootstrap intervals for the L3 rows of the main matrix.

The intervals in the main table are Wilson intervals over 100 streams. Those streams are drawn
without replacement from a pool of roughly 900 patients, so consecutive streams share most of
their patients and the intervals are optimistic.

This script recomputes four representative cells with a patient-level bootstrap: each replicate
draws its stream with replacement from the pool, so a patient can appear twice and the between-
replicate variability reflects the composition of the stream rather than only its order.

The comparison is informative either way. If the bootstrap intervals are close to the Wilson ones,
the dependence between streams was not doing much work; if they are wider, the main table is
reporting more precision than it has.
"""
from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pandas as pd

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
REPS = 200
STREAM = 600
ALPHA = 0.05


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def bootstrap_rate(tab, ref_curve, rng, reps=REPS):
    n = min(STREAM, int(0.9 * len(tab)))
    hits = 0
    for _ in range(reps):
        idx = rng.choice(len(tab), size=n, replace=True)      # key change
        st = tab.iloc[idx]
        cU, cL = L3.band_paths(st.y_pred.to_numpy(), st.y_true.to_numpy(int), ref_curve)
        a, _ = L3.first_alarm(cU, cL)
        hits += a is not None
    return hits / reps


def main():
    rng = np.random.default_rng(11)
    df = D.load_hourly()
    ctrl = df[df.role == "control"].copy()
    subj = ctrl.subject_id.unique().copy()
    rng.shuffle(subj)
    half = len(subj) // 2
    fit = ctrl[ctrl.subject_id.isin(set(subj[:half]))]
    mon = ctrl[ctrl.subject_id.isin(set(subj[half:]))]
    tf = L3.patient_table(fit)
    ref = L3.fit_curve(tf.y_pred.to_numpy(), tf.y_true.to_numpy())

    pool_ids = mon.subject_id.unique().copy()
    rng.shuffle(pool_ids)
    pool = mon[mon.subject_id.isin(set(pool_ids[:600]))]

    scen = {"null": (mon, 0.00, 0.00),
            "2020-22": (df[df.role == "test2"], 1.00, 0.00)}
    # label process on the pool
    lab = AX.label_process_shift(pool, rng)
    scen["label process"] = (lab, 0.76, 0.00)
    scen["GCS 50%"] = (AX.L3.rescore(AX.L3.perturb(pool, "gcs_default", 0.5, rng)),
                       0.01, 0.00)

    rows = []
    for name, (frame, wilson_rate, _) in scen.items():
        tab = L3.patient_table(frame)
        boot = bootstrap_rate(tab, ref, rng)
        k = int(round(wilson_rate * 100))
        wl, wh = wilson(k, 100)
        rows.append({"scenario": name,
                     "alarm_wilson": wilson_rate, "wilson_lo": wl, "wilson_hi": wh,
                     "alarm_bootstrap": boot})
        print(f"  {name:15s} wilson {wilson_rate:.2f} [{wl:.2f},{wh:.2f}]   "
              f"bootstrap {boot:.2f}", flush=True)

    pd.DataFrame(rows).to_csv(os.path.join(OUT, "cluster_ci.csv"), index=False)


if __name__ == "__main__":
    main()
