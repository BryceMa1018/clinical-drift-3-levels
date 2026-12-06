"""L3 v4: calibration-curve drift against a frozen reference curve, with a tolerance band.

What v2 and v3 got wrong: they compared a *global* running event rate to an *individual* predicted
risk. Conditional calibration is a curve, P(Y = 1 | R = r), so the estimate must be evaluated at
the patient's own risk score. Comparing a global mean to r makes every high-risk patient look
like an under-prediction and vice versa --- which is why the null alarmed 100% of the time.

The construction here is the drift version of the reference framework:

    g_ref(r)   calibration curve frozen at deployment, fitted on the reference era
    g_cur(r)   the same curve re-estimated on a sliding window of the stream
    band       g_ref(r) +/- c, an absolute tolerance in predicted probability

    E_U = [ g_cur(R)^Y (1-g_cur(R))^(1-Y) ] / [ dU^Y (1-dU)^(1-Y) ]   if g_cur > dU, else 1
    E_L = [ dL^Y (1-dL)^(1-Y) ] / [ g_cur(R)^Y (1-g_cur(R))^(1-Y) ]   if g_cur < dL, else 1
    M   = (prod E_U + prod E_L)/2,  alarm at 1/alpha

Under no drift g_cur approaches g_ref, the band is never left, and M stays at 1. The raw scores
need not be calibrated at all: the band is drawn around the reference curve, not around the
score, so an uncalibrated model is handled by construction.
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
from analysis import metrics as M  # noqa: E402
from analysis import scoring as S  # noqa: E402
from analysis.run_injection import apply_shift  # noqa: E402

OUT = os.path.join(HERE, "out")

os.makedirs(OUT, exist_ok=True)
ALPHA = 0.05
BAND = 0.02
STREAM = 600
WINDOW = 400
MIN_HIST = 120
REFIT = 25
REPS = 100
EPS = 1e-6


def _logit(x):
    x = np.clip(np.asarray(x, float), 1e-6, 1 - 1e-6)
    return np.log(x / (1 - x))


def fit_curve(R, Y):
    """logistic calibration curve g(r) = P(Y=1 | R=r); None if the window is degenerate"""
    Y = np.asarray(Y, int)
    if len(Y) < 30 or Y.sum() < 6 or (1 - Y).sum() < 6:
        return None
    lr = LogisticRegression()
    lr.fit(_logit(R).reshape(-1, 1), Y)
    return lambda r: lr.predict_proba(_logit(np.atleast_1d(r)).reshape(-1, 1))[:, 1]


def patient_table(frame):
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


def band_paths(R, Y, ref_curve, band=BAND, window=WINDOW, min_hist=MIN_HIST, refit=REFIT):
    """cumulative log evidence for the upper and lower bands"""
    R = np.clip(np.asarray(R, float), EPS, 1 - EPS)
    Y = np.asarray(Y, int)
    n = len(R)
    leU = np.zeros(n)
    leL = np.zeros(n)
    cur = ref_curve
    bufR, bufY = [], []
    for t in range(n):
        if len(bufR) >= min_hist and t % refit == 0:
            cand = fit_curve(np.asarray(bufR[-window:]), bufY[-window:])
            if cand is not None:
                cur = cand
        mu = float(cur(R[t])[0])
        base = float(ref_curve(R[t])[0])
        mu = min(max(mu, EPS), 1 - EPS)
        dU = min(1 - EPS, base + band)
        dL = max(EPS, base - band)
        if mu > dU:
            leU[t] = Y[t] * np.log(mu / dU) + (1 - Y[t]) * np.log((1 - mu) / (1 - dU))
        if mu < dL:
            # likelihood ratio of the observed rate against the band edge: numerator is the
            # estimate, denominator is the null bound. Writing it the other way round makes
            # the evidence accumulate with the wrong sign and the chart never fires.
            leL[t] = Y[t] * np.log(mu / dL) + (1 - Y[t]) * np.log((1 - mu) / (1 - dL))
        bufR.append(R[t])
        bufY.append(Y[t])
    return np.cumsum(leU), np.cumsum(leL)


def first_alarm(cumU, cumL, alpha=ALPHA):
    mU = np.exp(np.minimum(cumU, 700))
    mL = np.exp(np.minimum(cumL, 700))
    m = 0.5 * (mU + mL)
    hit = np.flatnonzero(m >= 1.0 / alpha)
    if not hit.size:
        return None, None
    i = int(hit[0])
    return i, ("upper" if cumU[i] >= cumL[i] else "lower")


def main():
    t0 = time.time()
    df = D.load_hourly()
    ctrl = df[df.role == "control"].copy()
    subj = ctrl.subject_id.unique().copy()
    rng = np.random.default_rng(11)
    rng.shuffle(subj)
    half = len(subj) // 2
    fit = ctrl[ctrl.subject_id.isin(set(subj[:half]))]
    mon = ctrl[ctrl.subject_id.isin(set(subj[half:]))]

    tf = patient_table(fit)
    ref_curve = fit_curve(tf.y_pred.to_numpy(), tf.y_true.to_numpy())
    print(f"reference curve on {len(tf)} patients  [{time.time()-t0:.0f}s]", flush=True)

    pool_ids = mon.subject_id.unique().copy()
    rng.shuffle(pool_ids)
    pool = mon[mon.subject_id.isin(set(pool_ids[:600]))]

    scen = {"null (control)": mon, "2017-19": df[df.role == "test1"],
            "2020-22": df[df.role == "test2"]}
    for kind, level, tag in (("temp_fahrenheit", 0.0, "temp -> F"),
                             ("gcs_default", 0.5, "GCS 50%"),
                             ("chart_delay", 0.0, "chart delay 6h")):
        scen[tag] = rescore(perturb(pool, kind, level, rng))
    print(f"scenarios ready  [{time.time()-t0:.0f}s]\n", flush=True)

    rows = []
    for name, frame in scen.items():
        tab = patient_table(frame)
        if len(tab) < 60:
            continue
        auroc = M.metrics(frame)["auroc"]
        alarms, delays, up, lo = [], [], 0, 0
        for _ in range(REPS):
            idx = rng.choice(len(tab), size=min(STREAM, int(0.85 * len(tab))), replace=False)
            st = tab.iloc[idx]
            cU, cL = band_paths(st.y_pred.to_numpy(), st.y_true.to_numpy(int), ref_curve)
            a, side = first_alarm(cU, cL)
            alarms.append(a is not None)
            if a is not None:
                delays.append(a)
                up += side == "upper"
                lo += side == "lower"
        rows.append({"scenario": name, "patients": len(tab), "auroc": auroc,
                     "alarm_rate": float(np.mean(alarms)),
                     "median_delay": float(np.median(delays)) if delays else np.nan,
                     "side_upper": up, "side_lower": lo})
        r = rows[-1]
        print(f"  {name:18s} AUROC={auroc:.3f}  alarm={r['alarm_rate']:.2f} "
              f"delay={r['median_delay']:.0f}  up={up} low={lo}", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "L3_band.csv"), index=False)
    print("\n" + out.round(3).to_string(index=False))
    print(f"\ntotal {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
