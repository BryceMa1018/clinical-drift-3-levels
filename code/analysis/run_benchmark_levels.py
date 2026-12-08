"""The same four functionals at level two, and two calibration functionals at level three.

Level one is in ``run_benchmark.py``. This file completes the grid so that the level axis and the
functional axis can be compared on the same perturbations: the same permutation scheme, the same
unit, the same batches, only the channel and the functional change.

Level two reads the score R; level three reads the pair (R, Y). The calibration statistics are
signed in nature but enter here as absolute gaps, so that a shift in either direction counts.

Output: ``out/benchmark_l23.csv``.
"""
from __future__ import annotations

import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")

from analysis import data as D  # noqa: E402
import run_ladder_l3 as L3  # noqa: E402
import run_benchmark as B  # noqa: E402

OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)


# ---------------------------------------------------------------- representations
def score_matrix(frame):
    """one row per admission: the mean predicted risk over its eligible hours"""
    d = frame[frame.evaluation_eligible & frame.y_true.notna()]
    g = d.groupby(["subject_id", "stay_id"], sort=False)["y_pred"].mean()
    return g.to_numpy(dtype=float).reshape(-1, 1)


def pair_matrix(frame):
    """one row per admission: the prediction and the label at the first eligible hour"""
    t = L3.patient_table(frame)
    return t[["y_pred", "y_true"]].to_numpy(dtype=float)


# ---------------------------------------------------------------- calibration functionals
def _ece(pairs, bins=10):
    r, y = pairs[:, 0], pairs[:, 1]
    edges = np.unique(np.quantile(r, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    idx = np.clip(np.digitize(r, edges[1:-1]), 0, len(edges) - 2)
    total = 0.0
    for k in range(len(edges) - 1):
        m = idx == k
        if m.sum():
            total += m.mean() * abs(y[m].mean() - r[m].mean())
    return float(total)


def _brier(pairs):
    r, y = pairs[:, 0], pairs[:, 1]
    return float(np.mean((r - y) ** 2))


def ece_gap(A, B):
    return abs(_ece(A) - _ece(B))


def brier_gap(A, B):
    return abs(_brier(A) - _brier(B))


def main():
    t0 = time.time()
    rng = np.random.default_rng(B.SEED + 1)
    df = D.load_hourly()
    control = df[df.role == "control"].copy()
    subjects = control.subject_id.unique().copy()
    rng.shuffle(subjects)
    half = len(subjects) // 2
    ref_frame = control[control.subject_id.isin(set(subjects[:half]))]
    base_frame = control[control.subject_id.isin(set(subjects[half:]))]

    S_ref = score_matrix(ref_frame)
    P_ref = pair_matrix(ref_frame)
    print(f"reference: {len(S_ref)} scores, {len(P_ref)} pairs", flush=True)

    rows = []
    for kind, level, tag in B.PLAN:
        t1 = time.time()
        # the perturbed inputs must be pushed back through the frozen model: without this the
        # score channel and the calibration channel never see the perturbation at all
        shifted = L3.rescore(L3.perturb(base_frame, kind, level, rng))
        S_bat = score_matrix(shifted)
        P_bat = pair_matrix(shifted)
        n2 = min(B.N_BAT, len(S_ref), len(S_bat))
        n3 = min(B.N_BAT, len(P_ref), len(P_bat))

        for draw in range(B.N_DRAWS):
            # level two: the score channel
            a = rng.choice(len(S_ref), n2, replace=False)
            b = rng.choice(len(S_bat), n2, replace=False)
            Z2 = np.vstack([S_ref[a], S_bat[b]])
            K = B.gram_from(Z2)
            p, obs = B.pvalue_mmd(K, n2, rng)
            rows.append(dict(perturbation=tag, level="L2", detector="mmd", draw=draw,
                             statistic=obs, p_value=p, detect=p <= B.ALPHA))
            for name in ("ks_max", "psi", "c2st"):
                p, obs = B.pvalue(Z2, n2, B.DETECTORS[name], rng)
                rows.append(dict(perturbation=tag, level="L2", detector=name, draw=draw,
                                 statistic=obs, p_value=p, detect=p <= B.ALPHA))

            # level three: the pair (R, Y)
            a = rng.choice(len(P_ref), n3, replace=False)
            b = rng.choice(len(P_bat), n3, replace=False)
            Z3 = np.vstack([P_ref[a], P_bat[b]])
            for name, fn in (("ece", ece_gap), ("brier", brier_gap)):
                p, obs = B.pvalue(Z3, n3, fn, rng)
                rows.append(dict(perturbation=tag, level="L3", detector=name, draw=draw,
                                 statistic=obs, p_value=p, detect=p <= B.ALPHA))
        print(f"  {tag:14s} {time.time()-t1:5.0f}s", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "benchmark_l23.csv"), index=False)
    summary = out.groupby(["perturbation", "level", "detector"]).detect.mean().reset_index()
    summary.to_csv(os.path.join(OUT, "benchmark_l23_summary.csv"), index=False)
    print(f"\ntotal {time.time()-t0:.0f}s")
    print(summary.pivot(index="perturbation", columns=["level", "detector"], values="detect")
          .round(2).to_string())


if __name__ == "__main__":
    main()
