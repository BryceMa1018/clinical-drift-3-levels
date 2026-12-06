"""Axis 4 on real treatment data.

Everything here is measured, not simulated. The treatment variable is whether the stay received
an antibiotic within the first 24 hours; severity is the hourly SOFA score; the outcome and the
prediction come from the delivered data.

Three things are computed.

1. How strongly the model's risk score predicts treatment, conditional on severity and era. This
   is the association the counterfactual framework rests on, and it is testable.

2. Whether treatment practice itself drifted across the three eras.

3. L3 against L4 on the real eras. L3 monitors observed calibration, L4 monitors calibration among
   untreated stays only. What cannot be measured here is whether an alarm is *correct* --- Y(0) is
   latent --- so this table reports alarm rates only. The semi-synthetic analysis remains the only
   place where correctness is observable.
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
from analysis import extracts as X  # noqa: E402
import run_ladder_l3_band as L3  # noqa: E402

OUT = X.ensure_out(os.path.join(HERE, "out"))
STREAM = 600
REPS = 60


def build():
    a = X.load_extract("abx_long.csv")
    sofa = X.load_extract("sofa_hourly.csv")
    h = D.load_hourly()

    tr = a[a.hr <= 24].groupby("stay_id").size().rename("n_abx").reset_index()
    tr["treated"] = 1
    tr = tr[["stay_id", "treated"]]

    e = h[(h.hr <= 24) & h.evaluation_eligible & h.y_true.notna()][
        ["stay_id", "role", "hr", "y_pred", "y_true"]]
    e = e.merge(tr, on="stay_id", how="left")
    e["treated"] = e.treated.fillna(0).astype(int)
    e = e.merge(sofa.rename(columns={"sofa": "sofa"}), on=["stay_id", "hr"], how="left")
    return e.dropna(subset=["sofa"]).reset_index(drop=True)


def logit(x):
    x = np.clip(np.asarray(x, float), 1e-6, 1 - 1e-6)
    return np.log(x / (1 - x))


def beta_model(e):
    """logit P(treated) = a + b logit(R) + c SOFA + era, with cluster-robust inference"""
    d = e.copy()
    d["lr"] = logit(d.y_pred)
    d["era_test1"] = (d.role == "test1").astype(float)
    d["era_test2"] = (d.role == "test2").astype(float)
    X = np.column_stack([np.ones(len(d)), d.lr, d.sofa, d.era_test1, d.era_test2])
    names = ["const", "logit(R)", "SOFA", "era_test1", "era_test2"]
    y = d.treated.to_numpy(float)

    beta = np.linalg.lstsq(X, y, rcond=None)[0]      # linear probability as a warm start
    b = np.zeros(X.shape[1])
    b[:] = beta
    for _ in range(50):                              # Newton-Raphson for the logit
        eta = X @ b
        p = 1 / (1 + np.exp(-eta))
        W = p * (1 - p)
        grad = X.T @ (y - p)
        H = X.T @ (X * W[:, None])
        step = np.linalg.solve(H + 1e-9 * np.eye(len(b)), grad)
        b += step
        if np.max(np.abs(step)) < 1e-8:
            break
    eta = X @ b
    p = 1 / (1 + np.exp(-eta))
    W = p * (1 - p)
    cov = np.linalg.inv(X.T @ (X * W[:, None]))      # naive; clustered below
    resid = (y - p)[:, None] * X
    cl = pd.DataFrame(resid).groupby(d.stay_id.to_numpy()).sum().to_numpy()
    G = len(cl)
    meat = cl.T @ cl
    cov_cl = cov @ meat @ cov * (G / max(1, G - 1))
    se = np.sqrt(np.diag(cov_cl))
    return pd.DataFrame({"term": names, "coef": b, "se": se,
                         "z": b / np.maximum(se, 1e-12)})


def run_rung(tab, ref_curve, rng, reps=REPS):
    if len(tab) < 200:
        return np.nan
    alarms = []
    n = min(STREAM, int(0.85 * len(tab)))
    for _ in range(reps):
        idx = rng.choice(len(tab), size=n, replace=False)
        st = tab.iloc[idx]
        cU, cL = L3.band_paths(st.y_pred.to_numpy(), st.y_true.to_numpy(int), ref_curve)
        a, _ = L3.first_alarm(cU, cL)
        alarms.append(a is not None)
    return float(np.mean(alarms))


def main():
    rng = np.random.default_rng(11)
    e = build()
    print(f"hourly rows with treatment and SOFA: {len(e)}  "
          f"stays {e.stay_id.nunique()}  treated rows {e.treated.mean():.3f}\n", flush=True)

    bt = beta_model(e)
    print("logit P(treated) ~ logit(R) + SOFA + era   (cluster-robust by stay)")
    print(bt.round(4).to_string(index=False))
    bt.to_csv(os.path.join(OUT, "real_beta.csv"), index=False)

    tab = e.groupby("role").apply(lambda g: pd.Series({
        "n_row": len(g),
        "abx_rate": g.treated.mean(),
        "sepsis_all": g.y_true.mean(),
        "sepsis_untreated": g.loc[g.treated == 0, "y_true"].mean(),
        "n_untreated": int((g.treated == 0).sum()),
    }), include_groups=False)
    print("\n" + tab.round(4).to_string())
    tab.to_csv(os.path.join(OUT, "real_treatment_by_era.csv"))

    ctrl = e[e.role == "control"]
    g3 = L3.fit_curve(ctrl.y_pred.to_numpy(), ctrl.y_true.to_numpy(int))
    g4 = L3.fit_curve(ctrl.loc[ctrl.treated == 0, "y_pred"].to_numpy(),
                      ctrl.loc[ctrl.treated == 0, "y_true"].to_numpy(int))
    print("\nreference curves fitted", flush=True)

    rows = []
    for role in ("control", "test1", "test2"):
        d = e[e.role == role]
        r3 = run_rung(d, g3, rng)
        r4 = run_rung(d[d.treated == 0], g4, rng)
        rows.append({"era": role, "rows": len(d), "n_untreated": int((d.treated == 0).sum()),
                     "L3_observed": r3, "L4_counterfactual": r4})
        print(f"  {role:8s} L3={r3:.2f}  L4={r4:.2f}", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "real_axis4.csv"), index=False)
    print("\n" + out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
