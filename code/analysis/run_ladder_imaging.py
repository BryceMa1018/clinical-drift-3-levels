"""Axis 4 in the imaging arm.

The imaging cohort adds something the sepsis cohort cannot: images and scores are frozen by
construction, so "the distribution channels are blind" is a fact rather than an inference.

Two implementations are reported side by side.

1. The experiment already run for the imaging paper (`70_performative.py`): a stratified
   calibration-deviation statistic on 150-image windows, wrapped in a CUSUM.

2. The band martingale used throughout the sepsis ladder, applied here to the same simulated
   deployment, so the two cohorts can be compared on one statistic.

They agree on the qualitative point and disagree on magnitude, and the disagreement is
informative: at a prevalence of 4%, an absolute tolerance band of 0.02 spans half the event rate,
so the band version can only fire on a shift larger than the phenomenon. That is the same
band-scale problem the sepsis arm runs into, arriving from the other direction.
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

import run_ladder_l3_band as L3  # noqa: E402

SPLIT = r"D:\image_data_mjb\analysis\nih_split"
VEC = r"D:\image_data_mjb\nih_drift\outputs"
MODEL = r"D:\image_data_mjb\nih_drift\models"
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)
FINDING = "Effusion"
STREAM = 900
REPS = 60
PI0, SLOPE, ONSET = 0.20, 25.0, 0.5


def load():
    ck = np.load(os.path.join(MODEL, "probe_imagenet.npz"), allow_pickle=True)
    j = [str(x) for x in ck["labels"]].index(FINDING)
    V = np.load(os.path.join(VEC, "vectors_in.npz"), allow_pickle=True)

    def lab(fn):
        d = pd.read_csv(os.path.join(SPLIT, fn)).sort_values("patient_id").reset_index(drop=True)
        return d["labels"].str.contains(FINDING, regex=False).to_numpy().astype(int)

    return (V["p_control"][:, j].astype(float), lab("control.csv"),
            V["p_test_syn"][:, j].astype(float), lab("test_syn.csv"))


def run(ref_curve, s, y0, pi, q, rng, untreated=False):
    n = min(STREAM, int(0.9 * len(s)))
    idx = rng.choice(len(s), size=n, replace=False)
    ss, yy0, pp = s[idx], y0[idx], pi[idx]

    A = np.zeros(n, dtype=int)
    on = int(ONSET * n)
    A[on:] = (rng.random(n - on) < pp[on:]).astype(int)

    y = yy0.copy()
    y[(A == 1) & (yy0 == 1) & (rng.random(n) < q)] = 0

    if untreated:
        keep = A == 0
        ss, y = ss[keep], y[keep]
        if len(ss) < 150:
            return None
    cU, cL = L3.band_paths(ss, y, ref_curve)
    a, _ = L3.first_alarm(cU, cL)
    return a is not None


def main():
    s_ctl, y_ctl, s_tst, y_tst = load()
    print(f"control {len(s_ctl)} images, prevalence {y_ctl.mean():.4f} | "
          f"test {len(s_tst)} images, prevalence {y_tst.mean():.4f}", flush=True)
    ref = L3.fit_curve(s_ctl, y_ctl)
    pi = PI0 + (1 - PI0) / (1 + np.exp(-SLOPE * (s_tst - np.median(s_tst[y_tst == 1]))))
    print(f"mean compliance {pi.mean():.3f}\n", flush=True)

    rows = []
    for q in (0.0, 0.5, 0.75, 1.0):
        rng = np.random.default_rng(700 + int(100 * q))
        r3 = [run(ref, s_tst, y_tst, pi, q, rng) for _ in range(REPS)]
        r4 = [run(ref, s_tst, y_tst, pi, q, rng, untreated=True) for _ in range(REPS)]
        r4 = [r for r in r4 if r is not None]
        rows.append({"q": q,
                     "L3_observed": float(np.mean(r3)),
                     "L4_counterfactual": float(np.mean(r4)) if r4 else np.nan,
                     "n_reps": len(r4)})
        print(f"  q={q:.2f}  L3={rows[-1]['L3_observed']:.2f}  "
              f"L4={rows[-1]['L4_counterfactual']:.2f}", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "imaging_axis4.csv"), index=False)
    print("\n" + out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
