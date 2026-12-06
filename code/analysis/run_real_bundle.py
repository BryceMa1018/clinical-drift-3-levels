"""Compare three treatment definitions for the real-data axis 4.

The delivered extraction separates order categories, which matters: `03-IV Fluid Bolus` is
resuscitation, `02-Fluids (Crystalloids)` is mostly maintenance, `16-Pre Admission/Non-ICU` is
fluid given before ICU admission, and `08-Antibiotics (IV)` is the diluent of an antibiotic. Only
the bolus category belongs in a resuscitation bundle.

Three definitions are compared: antibiotics alone, fluid bolus alone, and the bundle (either).
For each, the era decomposition and the subgroup regressions are reported, so it is visible
whether the choice of definition changes any conclusion.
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

OUT = X.ensure_out(os.path.join(HERE, "out"))
BOLUS_CAT = "03-IV Fluid Bolus"


def load():
    h = D.load_hourly()
    a = X.load_extract("abx_long.csv")
    f = X.load_extract("fluid_long.csv")

    abx = a[a.hr <= 24].groupby("stay_id").size().rename("n_abx").reset_index()
    abx["abx"] = 1
    abx = abx[["stay_id", "abx"]]

    # only the bolus order category is resuscitation; the other categories are maintenance,
    # pre-admission fluid and antibiotic diluent. A silent miss here would report a zero rate.
    is_bolus = X.select_category(f, "cat", BOLUS_CAT, context="fluid_long.csv")
    bol = f[is_bolus & (f.hr <= 24)].groupby("stay_id").value.sum().rename("bolus_ml")
    bol = bol.reset_index()
    bol["fluid"] = 1

    p = (h[(h.hr <= 24) & h.evaluation_eligible & h.y_true.notna()]
         .sort_values(["stay_id", "hr"])
         .groupby("stay_id", sort=False).first().reset_index()
         [["stay_id", "role", "y_pred", "y_true"]])
    p = p.merge(abx, on="stay_id", how="left").merge(bol, on="stay_id", how="left")
    p["abx"] = p.abx.fillna(0).astype(int)
    p["fluid"] = p.fluid.fillna(0).astype(int)
    p["bundle"] = ((p.abx + p.fluid) > 0).astype(int)
    p["bolus_ml"] = p.bolus_ml.fillna(0.0)
    return p


def logit(x):
    x = np.clip(np.asarray(x, float), 1e-6, 1 - 1e-6)
    return np.log(x / (1 - x))


def prop_change(p, col):
    c = p[p.role == "control"]
    t = p[p.role == "test2"]
    f = lambda d: (d[col].mean(),
                   d.loc[d[col] == 1, "y_true"].mean(),
                   d.loc[d[col] == 0, "y_true"].mean(),
                   d.y_true.mean())
    cc, tt = f(c), f(t)
    dP = tt[3] - cc[3]
    comp = 0.5 * ((cc[1] - cc[2]) + (tt[1] - tt[2])) * (tt[0] - cc[0])
    tr = 0.5 * (cc[0] + tt[0]) * (tt[1] - cc[1])
    un = 0.5 * (2 - cc[0] - tt[0]) * (tt[2] - cc[2])
    return {"treated_ctl": cc[0], "treated_t2": tt[0],
            "rate_treated_ctl": cc[1], "rate_treated_t2": tt[1],
            "rate_untreated_ctl": cc[2], "rate_untreated_t2": tt[2],
            "d_total": dP, "d_composition": comp, "d_treated": tr, "d_untreated": un}


def subgroup_era(p, col, grp):
    d = p[(p.role.isin(["control", "test2"])) & (p[col] == grp)].copy()
    if d.y_true.sum() < 10:
        return {"n": len(d), "events": int(d.y_true.sum()), "coef": np.nan, "z": np.nan}
    d["lr"] = logit(d.y_pred)
    d["era"] = (d.role == "test2").astype(float)
    X = np.column_stack([np.ones(len(d)), d.lr, d.era])
    y = d.y_true.to_numpy(float)
    b = np.zeros(3)
    b[0] = -3
    for _ in range(100):
        pr = 1 / (1 + np.exp(-(X @ b)))
        W = np.maximum(pr * (1 - pr), 1e-8)
        try:
            st = np.linalg.solve(X.T @ (X * W[:, None]) + 1e-9 * np.eye(3), X.T @ (y - pr))
        except Exception:
            break
        b += st
        if np.max(np.abs(st)) < 1e-9:
            break
    pr = 1 / (1 + np.exp(-(X @ b)))
    W = np.maximum(pr * (1 - pr), 1e-8)
    cov = np.linalg.inv(X.T @ (X * W[:, None]))
    res = (y - pr)[:, None] * X
    cl = pd.DataFrame(res).groupby(d.stay_id.to_numpy()).sum().to_numpy()
    G = len(cl)
    covc = cov @ (cl.T @ cl) @ cov * (G / max(1, G - 1))
    se = np.sqrt(np.diag(covc))
    return {"n": len(d), "events": int(d.y_true.sum()), "coef": b[2], "z": b[2] / se[2]}


def main():
    p = load()
    print(f"patients {len(p)}  |  abx {p.abx.mean():.3f}  fluid bolus {p.fluid.mean():.3f}  "
          f"bundle {p.bundle.mean():.3f}\n")
    p.to_csv(os.path.join(OUT, "real_bundle_patient.csv"), index=False)

    rows = []
    for col in ("abx", "fluid", "bundle"):
        d = prop_change(p, col)
        d["definition"] = col
        for grp in (1, 0):
            r = subgroup_era(p, col, grp)
            d[f"era_{'treated' if grp else 'untreated'}"] = (
                f"{r['coef']:+.3f} (z={r['z']:+.1f}, n={r['n']}, ev={r['events']})"
                if np.isfinite(r["coef"]) else f"n/a (n={r['n']}, ev={r['events']})")
        rows.append(d)
        print(f"--- {col} ---")
        print(f"  treated share  {d['treated_ctl']:.3f} -> {d['treated_t2']:.3f}")
        print(f"  treated rate   {d['rate_treated_ctl']:.4f} -> {d['rate_treated_t2']:.4f}")
        print(f"  untreated rate {d['rate_untreated_ctl']:.4f} -> {d['rate_untreated_t2']:.4f}")
        print(f"  decomposition  total {d['d_total']:+.4f} = comp {d['d_composition']:+.4f}"
              f" + treated {d['d_treated']:+.4f} + untreated {d['d_untreated']:+.4f}")
        print(f"  era | treated    {d['era_treated']}")
        print(f"  era | untreated  {d['era_untreated']}\n")

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "real_bundle_compare.csv"), index=False)
    print(out[["definition", "treated_ctl", "d_total", "d_treated", "d_untreated"]]
          .round(4).to_string(index=False))


if __name__ == "__main__":
    main()
