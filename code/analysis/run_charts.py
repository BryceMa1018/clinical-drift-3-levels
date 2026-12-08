"""Four ways to turn batch statistics into alarms, compared at a matched false-alarm budget.

The batch statistic is held fixed (MMD on the score channel) and only the aggregating rule changes:

    one-shot    alarm if any standardised batch statistic exceeds a calibrated constant
    CUSUM one   S_b = max(0, S_{b-1} + Z_b - k), alarm when it crosses h
    CUSUM two   the same on both sides, alarm when either crosses h
    EWMA        W_b = lam*Z_b + (1-lam)*W_{b-1}, alarm when |W_b|/sd(W) crosses L

Every rule is calibrated on null streams to the same per-stream false-alarm rate over ten looks,
which is the only way the comparison is fair: a chart given a larger budget always looks better.

The perturbation is applied to a *fraction* gamma of each batch rather than to all of it. Applying
it to every admission saturates every chart at the first look and the comparison degenerates; the
dose-response in gamma is the informative design, and it is also the realistic one, since a drift
usually reaches part of the caseload before it reaches all of it.

Output: ``out/charts.csv``.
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

N_REF = 300
BATCH = 100
LOOKS = 10
ALPHA = 0.05
N_CAL = 200
N_EVAL = 30
K = 0.5
LAM = 0.2
SEED = 9901
GAMMAS = (0.02, 0.05, 0.10, 0.20, 0.50, 1.00)
PERTURBATIONS = [("temp_fahrenheit", 0.0, "temp -> F"), ("gcs_default", 0.50, "GCS 50%")]

RULES = ("one-shot", "cusum1", "cusum2", "ewma")


# ---------------------------------------------------------------- the statistic
def mmd_fast(A, Bmat):
    """squared MMD with an RBF kernel, computed from inner products rather than differences"""
    Z = np.vstack([A, Bmat])
    norms = np.einsum("ij,ij->i", Z, Z)
    sq = norms[:, None] + norms[None, :] - 2.0 * (Z @ Z.T)
    np.maximum(sq, 0.0, out=sq)
    off = sq[np.triu_indices_from(sq, k=1)]
    med = float(np.median(off)) if off.size else 1.0
    Kmat = np.exp(-sq / max(med, 1e-12))
    n, m = len(A), len(Bmat)
    return float(Kmat[:n, :n].sum() / n ** 2 + Kmat[n:, n:].sum() / m ** 2
                 - 2 * Kmat[:n, n:].sum() / (n * m))


# ---------------------------------------------------------------- the charts
def chart_stat(Z, rule, k=K, lam=LAM):
    if rule == "one-shot":
        return float(np.max(Z))
    if rule in {"cusum1", "cusum2"}:
        s = s2 = m = m2 = 0.0
        for z in Z:
            s = max(0.0, s + z - k)
            m = max(m, s)
            if rule == "cusum2":
                s2 = max(0.0, s2 - z - k)
                m2 = max(m2, s2)
        return max(m, m2) if rule == "cusum2" else m
    w = m = 0.0
    for z in Z:
        w = lam * z + (1 - lam) * w
        m = max(m, abs(w) / np.sqrt(lam / (2 - lam)))
    return m


def alarm_at(Z, rule, thr, k=K, lam=LAM):
    """the 1-based look at which the chart fires, or 0"""
    if rule == "one-shot":
        hit = np.flatnonzero(Z > thr)
        return int(hit[0] + 1) if hit.size else 0
    if rule in {"cusum1", "cusum2"}:
        s = s2 = 0.0
        for b, z in enumerate(Z, start=1):
            s = max(0.0, s + z - k)
            best = s
            if rule == "cusum2":
                s2 = max(0.0, s2 - z - k)
                best = max(s, s2)
            if best > thr:
                return b
        return 0
    w = 0.0
    for b, z in enumerate(Z, start=1):
        w = lam * z + (1 - lam) * w
        if abs(w) / np.sqrt(lam / (2 - lam)) > thr:
            return b
    return 0


# ---------------------------------------------------------------- the streams
def streams(X_ref, X_base, X_pert, gamma, rng, n_streams):
    """ten batches of 100 admissions, a fraction gamma of them drawn from the perturbed pool"""
    out = np.empty((n_streams, LOOKS))
    n_pool = len(X_base)
    room = min(BATCH * LOOKS, n_pool)
    for s in range(n_streams):
        idx = rng.choice(n_pool, room, replace=False)
        X = X_base[idx].copy()
        if gamma > 0:
            take = rng.random(len(idx)) < gamma
            if take.any():
                X[take] = X_pert[idx[take]]
        for b in range(LOOKS):
            chunk = X[b * BATCH:min((b + 1) * BATCH, len(X))]
            if len(chunk) >= 20:
                out[s, b] = mmd_fast(X_ref, chunk)
    return out


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    cols = D.dynamic_columns()
    df = D.load_hourly()
    control = df[df.role == "control"].copy()
    subjects = control.subject_id.unique().copy()
    rng.shuffle(subjects)
    third = len(subjects) // 3
    ref_frame = control[control.subject_id.isin(set(subjects[:third]))]
    base_frame = control[control.subject_id.isin(set(subjects[third:]))]
    assert base_frame.stay_id.nunique() >= BATCH * LOOKS, "the pool cannot fill one stream"

    ref_sum = B.summarise(ref_frame, cols)
    raw_ref = ref_sum[cols].to_numpy(dtype=float)
    fill = np.nan_to_num(np.nanmedian(raw_ref, axis=0), nan=0.0)
    mu = np.nan_to_num(np.nanmean(raw_ref, axis=0), nan=0.0)
    sd = np.nan_to_num(np.nanstd(raw_ref, axis=0), nan=0.0)
    sd[sd < 1e-9] = 1.0
    X_ref = B.matrix(ref_sum, cols, fill, mu, sd)
    X_base = B.matrix(B.summarise(base_frame, cols), cols, fill, mu, sd)
    print(f"reference {len(X_ref)} | pool {len(X_base)}", flush=True)

    null_raw = streams(X_ref, X_base, X_base, 0.0, rng, N_CAL)
    m0, s0 = float(np.nanmean(null_raw)), float(np.nanstd(null_raw, ddof=1))
    Zcal = (null_raw - m0) / s0
    thr = {r: float(np.quantile([chart_stat(z, r) for z in Zcal], 1 - ALPHA)) for r in RULES}
    print("thresholds at a 5% per-stream rate:", {k: round(v, 2) for k, v in thr.items()},
          flush=True)

    rows = []
    for rule in RULES:
        d = [alarm_at(z, rule, thr[rule]) for z in Zcal[:N_EVAL]]
        rows.append(dict(perturbation="no change", gamma=0.0, rule=rule,
                         detect=float(np.mean(np.array(d) > 0)),
                         delay=float(np.median([x for x in d if x])) if any(d) else np.nan))
    print(f"  no change   [{time.time()-t0:.0f}s]", flush=True)

    for kind, level, tag in PERTURBATIONS:
        shifted = L3.rescore(L3.perturb(base_frame, kind, level, rng))
        X_pert = B.matrix(B.summarise(shifted, cols), cols, fill, mu, sd)
        for gamma in GAMMAS:
            raw = streams(X_ref, X_base, X_pert, gamma, rng, N_EVAL)
            Z = (raw - m0) / s0
            for rule in RULES:
                d = [alarm_at(z, rule, thr[rule]) for z in Z]
                fired = [x for x in d if x]
                rows.append(dict(perturbation=tag, gamma=gamma, rule=rule,
                                 detect=float(np.mean(np.array(d) > 0)),
                                 delay=float(np.median(fired)) if fired else np.nan))
            print(f"  {tag:11s} gamma={gamma:<5} [{time.time()-t0:.0f}s]", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "charts.csv"), index=False)
    print(f"\ntotal {time.time()-t0:.0f}s")
    for tag in ["no change"] + [p[2] for p in PERTURBATIONS]:
        sub = out[out.perturbation == tag]
        print(f"\n{tag} — detection rate")
        print(sub.pivot(index="gamma", columns="rule", values="detect").round(2).to_string())
        print(f"{tag} — median delay")
        print(sub.pivot(index="gamma", columns="rule", values="delay").round(1).to_string())


if __name__ == "__main__":
    main()
