"""The fourth axis: feedback. L3 fires wrongly; L4 does not fire at all.

Performativity in the semi-synthetic form. Real patients, real model, real predictions; only the
treatment decision and its effect on the outcome are simulated, which is the same design the
reference paper uses for its clinical illustration.

  Z            a severity covariate (standardised GCS, withheld from R only conceptually)
  pi(R)        P(treated | R), increasing in the risk score --- clinician trust
  A ~ Bern(pi(R))
  Y(0)         the delivered label, read as the untreated potential outcome
  Y(1)         Y(0) with a fraction q of events prevented
  Y_obs        A*Y(1) + (1-A)*Y(0)

The deployment story is that the model's influence on decisions grows after go-live: the
reference era uses a flat pi, the monitoring stream a steep one. Nothing about X, R or Y(0)
changes. Two rungs react differently:

  L3  reads (R, Y_obs) --- the observed calibration. It moves, because treatment removes events
      among the patients the model flags. It fires, and it is wrong.
  L4  reads (R, Y_obs) on A = 0 only --- the counterfactual calibration. Under ignorability,
      which holds by construction here, that equals the untreated risk. It does not move, and
      it does not fire.

A second variant adds genuine counterfactual degradation (a drop in the prevalence of Y(0)) so
that the two rungs can be separated: there L4 fires correctly while L3 fires for the wrong
reason.
"""
from __future__ import annotations

import os
import sys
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

OUT = os.path.join(HERE, "out")

os.makedirs(OUT, exist_ok=True)
STREAM = 800
REPS = 40
Q_EFFECT = 0.7          # share of untreated events that treatment prevents
PI_REF = (-2.20, 0.10)  # (intercept, slope on logit R) before deployment: flat, low
PI_MON = (0.20, 1.20)   # after deployment: strongly increasing in the risk score


def logit(x):
    x = np.clip(np.asarray(x, float), 1e-6, 1 - 1e-6)
    return np.log(x / (1 - x))


def treat(R, params, z, rng):
    a, b = params
    p = 1.0 / (1.0 + np.exp(-(a + b * logit(R) + 0.3 * z)))
    return rng.binomial(1, p)


def simulate(tab, params, rng, prevent=Q_EFFECT, flip_share=0.0):
    """returns the frame with A, Y(0), Y_obs"""
    d = tab.copy()
    R = d.y_pred.to_numpy(float)
    z = (d.hr.to_numpy(float) - d.hr.mean()) / (d.hr.std() + 1e-9)
    A = treat(R, params, z, rng)

    y0 = d.y_true.to_numpy(int).copy()
    if flip_share > 0:                       # genuine counterfactual degradation
        pos = np.flatnonzero(y0 == 1)
        kill = rng.choice(pos, size=int(round(flip_share * len(pos))), replace=False)
        y0[kill] = 0
    y1 = y0.copy()
    treated = np.flatnonzero(A == 1)
    prevented = treated[rng.random(len(treated)) < prevent]
    y1[prevented] = 0

    d["A"] = A
    d["y0"] = y0
    d["y_true"] = np.where(A == 1, y1, y0)
    return d


def counterfactual_auroc(d):
    y = d.y0.to_numpy(int)
    if y.sum() == 0 or y.sum() == len(y):
        return np.nan
    return float(roc_auc_score(y, d.y_pred.to_numpy(float)))


def run_rung(tab, ref_curve, rng, reps=REPS, mask=None):
    """alarm rate for one rung on a stream drawn from tab (optionally restricted to a subset)"""
    sub = tab if mask is None else tab[mask]
    if len(sub) < 120:
        return np.nan, np.nan
    alarms, delays = [], []
    n = min(STREAM, int(0.95 * len(sub)))
    for _ in range(reps):
        idx = rng.choice(len(sub), size=n, replace=False)
        st = sub.iloc[idx]
        cU, cL = L3.band_paths(st.y_pred.to_numpy(), st.y_true.to_numpy(int), ref_curve)
        a, _ = L3.first_alarm(cU, cL)
        alarms.append(a is not None)
        if a is not None:
            delays.append(a)
    return float(np.mean(alarms)), (float(np.median(delays)) if delays else np.nan)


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
    tm = L3.patient_table(mon)

    # reference era: the model has little influence yet
    ref = simulate(tf, PI_REF, rng)
    # monitoring stream: the model now steers treatment
    nfb = simulate(tm, PI_REF, rng)          # controls for the simulation itself
    fb = simulate(tm, PI_MON, rng)           # feedback only, no true harm
    fbh = simulate(tm, PI_MON, rng, flip_share=0.5)   # feedback plus real degradation
    harm = simulate(tm, PI_REF, rng, flip_share=0.5)  # real degradation only

    g3 = L3.fit_curve(ref.y_pred.to_numpy(), ref.y_true.to_numpy())
    g4 = L3.fit_curve(ref.loc[ref.A == 0, "y_pred"].to_numpy(),
                      ref.loc[ref.A == 0, "y_true"].to_numpy())
    print(f"reference era: treated share {(ref.A == 1).mean():.2f}, "
          f"observed rate {ref.y_true.mean():.3f}, untreated rate "
          f"{ref.loc[ref.A == 0, 'y_true'].mean():.3f}", flush=True)

    rows = []
    for name, d in (("no feedback", nfb), ("feedback", fb),
                    ("harm only", harm), ("feedback + harm", fbh)):
        r3, d3 = run_rung(d, g3, rng)
        r4, d4 = run_rung(d, g4, rng, mask=(d.A == 0).to_numpy())
        cf = counterfactual_auroc(d)
        rows.append({"scenario": name,
                     "treated_share": float((d.A == 1).mean()),
                     "observed_rate": float(d.y_true.mean()),
                     "cf_rate": float(d.y0.mean()),
                     "cf_auroc": cf,
                     "L3_observed_cal": r3,
                     "L4_counterfactual_cal": r4})
        r = rows[-1]
        print(f"  {name:16s} treated={r['treated_share']:.2f} "
              f"obs_rate={r['observed_rate']:.3f} cf_rate={r['cf_rate']:.3f} "
              f"CF-AUROC={cf:.3f} | L3={r3:.2f} L4={r4:.2f}", flush=True)

    out = pd.DataFrame(rows)
    base = out.loc[out.scenario == "no feedback", "cf_auroc"].iloc[0]
    out["d_cf_auroc"] = out.cf_auroc - base
    out.to_csv(os.path.join(OUT, "L_feedback.csv"), index=False)
    print("\n" + out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
