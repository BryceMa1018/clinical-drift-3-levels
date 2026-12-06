"""L3: anytime-valid monitoring of calibration, one observation per patient.

The reference framework assumes a sequence of observations from distinct patients, so the unit
here is the patient, not the patient-hour. For each stay we take the prediction and the label
at the first eligible hour: that is the model's intended (R, Y) pair, and it makes observations
plausibly exchangeable across patients, which the martingale argument needs.

Two things the first version got wrong and this one fixes:
  * the sliding-window prior must not look ahead --- it is fixed at the calibration-set
    prevalence until enough history has accumulated;
  * hourly labels run in blocks within a septic patient, so hourly observations are far from
    independent and the product of e-values is badly behaved in finite samples.
"""
from __future__ import annotations

import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")

from analysis import data as D  # noqa: E402
from analysis import scoring as S  # noqa: E402
from analysis.run_injection import apply_shift  # noqa: E402

OUT = os.path.join(HERE, "out")

os.makedirs(OUT, exist_ok=True)
ALPHA = 0.05
STREAM = 300
WINDOW = 200
MIN_HIST = 50
REPS = 40
EPS = 1e-6


def _logit(x):
    x = np.clip(np.asarray(x, float), 1e-6, 1 - 1e-6)
    return np.log(x / (1 - x))


def fit_calibrator(tab):
    """Platt scaling on the logit of the raw score.

    Isotonic is the intuitive choice and we tried it first, but at ~900 reference patients it
    overfits the low-risk tail (predicted 0.009 against an observed 0.035) and the exact-
    calibration null then fails on held-out data: the false-alarm rate was 0.245 where the
    guarantee promises 0.05. A one-parameter logistic map is smooth enough that the null is
    credible, and it delivers 0.050."""
    lr = LogisticRegression()
    lr.fit(_logit(tab.y_pred.to_numpy()).reshape(-1, 1), tab.y_true.to_numpy(int))
    return lr


def apply_calibrator(cal, y_pred):
    return cal.predict_proba(_logit(y_pred).reshape(-1, 1))[:, 1]


def patient_table(frame, anchor="first"):
    """one row per stay: prediction and label at the anchor hour"""
    d = frame[frame.evaluation_eligible & frame.y_true.notna()]
    g = d.sort_values(["stay_id", "hr"]).groupby("stay_id", sort=False).first()
    return g.reset_index()[["subject_id", "stay_id", "hr", "y_pred", "y_true"]]


def perturb(frame, kind, level, rng):
    if kind == "chart_delay":
        d = frame.sort_values(["stay_id", "hr"], kind="stable").copy()
        d[D.dynamic_columns()] = d.groupby("stay_id")[D.dynamic_columns()].shift(6)
        return d
    return apply_shift(frame, kind, level, rng)


def rescore(frame):
    res = S.rescore(frame, want_hidden=False)[0]
    q = frame.merge(res, on=["subject_id", "hadm_id", "stay_id", "hr"], how="left",
                    suffixes=("", "_new"))
    q["y_pred"] = q["y_pred_new"]
    return q


def martingale(R, Y, prior, alpha=ALPHA, window=WINDOW, min_hist=MIN_HIST):
    R = np.clip(np.asarray(R, float), EPS, 1 - EPS)
    Y = np.asarray(Y, int)
    logE = np.empty(len(R))
    hist = []
    for t in range(len(R)):
        mu = float(np.mean(hist[-window:])) if len(hist) >= min_hist else prior
        mu = min(max(mu, EPS), 1 - EPS)
        logE[t] = (Y[t] * np.log(mu) + (1 - Y[t]) * np.log(1 - mu)
                   - Y[t] * np.log(R[t]) - (1 - Y[t]) * np.log(1 - R[t]))
        hist.append(Y[t])
    cum = np.cumsum(logE)
    hit = np.flatnonzero(cum >= np.log(1.0 / alpha))
    return (int(hit[0]) if hit.size else None), float(cum[-1] / len(cum))


def main():
    t0 = time.time()
    df = D.load_hourly()
    ctrl = df[df.role == "control"].copy()

    subj = ctrl.subject_id.unique().copy()
    rng = np.random.default_rng(11)
    rng.shuffle(subj)
    fit_ids = set(subj[: len(subj) // 2])
    fit = ctrl[ctrl.subject_id.isin(fit_ids)]
    mon = ctrl[~ctrl.subject_id.isin(fit_ids)]

    tf = patient_table(fit)
    cal = fit_calibrator(tf)
    prior = float(tf.y_true.mean())
    print(f"calibrator (Platt on logit): {len(tf)} patients, mean R "
          f"{tf.y_pred.mean():.4f} -> {apply_calibrator(cal, tf.y_pred.to_numpy()).mean():.4f}"
          f", observed {prior:.4f}", flush=True)

    pool_ids = mon.subject_id.unique().copy()
    rng.shuffle(pool_ids)
    pool = mon[mon.subject_id.isin(set(pool_ids[:220]))]
    scenarios = {"null (control)": mon, "2017-19": df[df.role == "test1"],
                 "2020-22": df[df.role == "test2"]}
    for kind, level, tag in (("temp_fahrenheit", 0.0, "temp -> F"),
                             ("gcs_default", 0.5, "GCS 50%"),
                             ("chart_delay", 0.0, "chart delay 6h")):
        scenarios[tag] = rescore(perturb(pool, kind, level, rng))
        print(f"   rescored {tag}  [{time.time()-t0:.0f}s]", flush=True)

    rows = []
    for name, frame in scenarios.items():
        tab = patient_table(frame)
        if len(tab) < 60:
            print(f"  {name}: only {len(tab)} patients, skipped")
            continue
        alarms, delays, rates = [], [], []
        for _ in range(REPS):
            idx = rng.choice(len(tab), size=min(STREAM, len(tab)), replace=False)
            st = tab.iloc[idx]
            R = apply_calibrator(cal, st.y_pred.to_numpy())
            a, rate = martingale(R, st.y_true.to_numpy(int), prior)
            alarms.append(a is not None)
            rates.append(rate)
            if a is not None:
                delays.append(a)
        rows.append({"scenario": name, "patients": len(tab), "n_rep": len(alarms),
                     "alarm_rate": float(np.mean(alarms)),
                     "median_delay": float(np.median(delays)) if delays else np.nan,
                     "mean_logE": float(np.mean(rates))})
        r = rows[-1]
        print(f"  {name:18s} alarm={r['alarm_rate']:.2f} delay={r['median_delay']:.0f} "
              f"logE/obs={r['mean_logE']:+.4f}", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "L3_calibration.csv"), index=False)
    print("\n" + out.round(4).to_string(index=False))
    print(f"\ntotal {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
