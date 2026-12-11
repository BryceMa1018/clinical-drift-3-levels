"""The fallback experiment: what a lower level buys you while the labels are in transit.

A stream of ten batches of sixty admissions is drawn from one pool. A drift starts with the first
batch and reaches a fraction gamma of the caseload. Three monitors read the same stream:

    L1  kernel distance on the 52-variable covariate summary
    L2  kernel distance on the mean raw score per admission
    L3  the gap between the observed event rate and the calibrated predicted rate

Each is wrapped in the same CUSUM with allowance 0.5; the thresholds come from four hundred
drift-free streams and give a per-stream false-alarm rate of 0.05. Holding the aggregation fixed
is the point: the only thing that differs between the three is the data they read.

Two details are not optional.

The covariate scaling and the calibration map are frozen on the reference era. A deployed monitor
freezes them once; standardising each frame on itself would normalise away the shift being
measured, and the raw scores here are heavily miscalibrated (mean 0.49 against a prevalence of
0.11), so the level-three statistic is meaningless without the map.

The level-three statistic is signed, so its chart is two-sided. A one-sided chart on a quantity
that can move either way has no power against one of the two directions.

Outputs, per family, gamma and label lag: the probability of ever alarming, the median delay, and
the probability that the model had actually degraded when the alarm fired.

Writes ``out/fallback_lag.csv``.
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
import run_ladder_l3 as L3  # noqa: E402
import run_benchmark as B  # noqa: E402

OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)

BATCH = 60
N_BATCH = 10
N_CAL = 400
N_REP = 60
ALPHA = 0.05
K_ALLOW = 0.5
SEED = 2026
GAMMAS = (0.05, 0.10, 0.20, 0.50)
LAGS = (0, 1, 2, 3)
FAMILIES = [("gcs_default", 1.0, "GCS 50%"), ("temp_fahrenheit", 0.0, "temp -> F")]
HARM_EPS = 0.005


# ---------------------------------------------------------------- statistics
def _sq(A, Bm):
    na = np.einsum("ij,ij->i", A, A)
    nb = np.einsum("ij,ij->i", Bm, Bm)
    sq = na[:, None] + nb[None, :] - 2.0 * A @ Bm.T
    np.maximum(sq, 0.0, out=sq)
    return sq


def mmd2(A, Bm, bandwidth):
    Z = np.vstack([A, Bm])
    sq = _sq(Z, Z)
    K = np.exp(-sq / bandwidth)
    n, m = len(A), len(Bm)
    return float(K[:n, :n].sum() / n ** 2 + K[n:, n:].sum() / m ** 2
                 - 2 * K[:n, n:].sum() / (n * m))


def median_bandwidth(A, Bm):
    Z = np.vstack([A, Bm])
    sq = _sq(Z, Z)
    off = sq[np.triu_indices_from(sq, k=1)]
    return max(float(np.median(off)) if off.size else 1.0, 1e-12)


# ---------------------------------------------------------------- the charts
def cusum_alarm(z, h, two_sided=False, k=K_ALLOW):
    """1-based look of the first alarm, or 0"""
    up = dn = 0.0
    for t, v in enumerate(z, start=1):
        up = max(0.0, up + v - k)
        if up > h:
            return t
        if two_sided:
            dn = max(0.0, dn - v - k)
            if dn > h:
                return t
    return 0


def cusum_max(z, two_sided=False, k=K_ALLOW):
    up = dn = m = 0.0
    for v in z:
        up = max(0.0, up + v - k)
        m = max(m, up)
        if two_sided:
            dn = max(0.0, dn - v - k)
            m = max(m, dn)
    return m


def lagged(z, lag):
    """with labels lag looks late the chart has no data for the first lag looks"""
    if lag == 0:
        return z
    shifted = np.zeros_like(z)
    shifted[lag:] = z[:-lag]
    return shifted


# ---------------------------------------------------------------- the stream
def draw_stream(n, rng, n_batch=N_BATCH, batch=BATCH):
    return [rng.choice(n, batch, replace=False) for _ in range(n_batch)]


def stats_for(tab, idx, ref, bw_x, bw_r):
    out = []
    for ix in idx:
        t1 = mmd2(ref["X"], tab["X"][ix], bw_x)
        t2 = mmd2(ref["R"][:, None], tab["R"][ix][:, None], bw_r)
        t3 = float(tab["y_true"][ix].mean() - tab["p_cal"][ix].mean())
        out.append((t1, t2, t3))
    return np.asarray(out)


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    cols = D.dynamic_columns()
    df = D.load_hourly()
    ctrl = df[df.role == "control"].copy()
    subj = ctrl.subject_id.unique().copy()
    rng.shuffle(subj)
    half = len(subj) // 2
    ref_frame = ctrl[ctrl.subject_id.isin(set(subj[:half]))]
    pool_frame = ctrl[ctrl.subject_id.isin(set(subj[half:]))]

    def raw_table(frame):
        summ = B.summarise(frame, cols).set_index("stay_id")
        pt = L3.patient_table(frame).set_index("stay_id")
        return summ.join(pt[["y_pred", "y_true"]], how="inner")

    # everything is frozen on the reference era
    ref_j = raw_table(ref_frame)
    raw_ref = ref_j[cols].to_numpy(float)
    fill = np.nan_to_num(np.nanmedian(raw_ref, axis=0), nan=0.0)
    mu = np.nan_to_num(np.nanmean(raw_ref, axis=0), nan=0.0)
    sd = np.nan_to_num(np.nanstd(raw_ref, axis=0), nan=0.0)
    sd[sd < 1e-9] = 1.0
    calibrator = L3.fit_calibrator(ref_j)

    def table(frame, j=None):
        j = raw_table(frame) if j is None else j
        X = B.matrix(j.reset_index(), cols, fill, mu, sd)
        return {"X": X,
                "R": j["y_pred"].to_numpy(float),
                "y_pred": j["y_pred"].to_numpy(float),
                "p_cal": L3.apply_calibrator(calibrator, j["y_pred"].to_numpy(float)),
                "y_true": j["y_true"].to_numpy(float).astype(int),
                "stay": j.index.to_numpy()}

    ref = table(ref_frame, ref_j)
    base = table(pool_frame)
    print(f"reference {len(ref['X'])} | pool {len(base['X'])}  [{time.time()-t0:.0f}s]", flush=True)
    bw_x = median_bandwidth(ref["X"], base["X"])
    bw_r = median_bandwidth(ref["R"][:, None], base["R"][:, None])

    # ---- calibration on drift-free streams
    cal = np.empty((N_CAL, N_BATCH, 3))
    for c in range(N_CAL):
        cal[c] = stats_for(base, draw_stream(len(base["X"]), rng), ref, bw_x, bw_r)
    mu_cal = cal.mean(axis=(0, 1))
    sd_cal = cal.std(axis=(0, 1), ddof=1) + 1e-12
    z_cal = (cal - mu_cal) / sd_cal
    two = {"L1": False, "L2": False, "L3": True}
    thr = {}
    for j, name in enumerate(("L1", "L2", "L3")):
        mx = np.array([cusum_max(z_cal[c, :, j], two[name]) for c in range(N_CAL)])
        thr[name] = float(np.quantile(mx, 1 - ALPHA))
    print("thresholds:", {k: round(v, 2) for k, v in thr.items()}, flush=True)

    base_auc = roc_auc_score(base["y_true"], base["y_pred"])
    rows = []
    for kind, level, tag in FAMILIES:
        pert_frame = L3.rescore(L3.perturb(pool_frame, kind, level, rng))
        pert = table(pert_frame)
        assert len(pert["X"]) == len(base["X"]), "the two pools must align row for row"
        assert np.array_equal(np.sort(pert["stay"]), np.sort(base["stay"]))
        for gamma in GAMMAS:
            harms, a1, a2 = [], [], []
            a3 = {lag: [] for lag in LAGS}
            for _ in range(N_REP):
                take = rng.random(len(base["X"])) < gamma
                mixed = {k: np.where(take if base[k].ndim == 1 else take[:, None],
                                     pert[k], base[k])
                         for k in ("X", "R", "p_cal", "y_true")}
                harms.append(roc_auc_score(mixed["y_true"],
                                           np.where(take, pert["R"], base["R"])) - base_auc)
                st = stats_for(mixed, draw_stream(len(mixed["X"]), rng), ref, bw_x, bw_r)
                z = (st - mu_cal) / sd_cal
                a1.append(cusum_alarm(z[:, 0], thr["L1"]))
                a2.append(cusum_alarm(z[:, 1], thr["L2"]))
                for lag in LAGS:
                    a3[lag].append(cusum_alarm(lagged(z[:, 2], lag), thr["L3"], two_sided=True))
            harm = float(np.mean(harms))
            real = abs(harm) > HARM_EPS
            a1, a2 = np.array(a1), np.array(a2)
            for lag in LAGS:
                a = np.array(a3[lag])
                f1, f2, f3 = a1 > 0, a2 > 0, a > 0
                rows.append({
                    "family": tag, "gamma": gamma, "lag": lag, "harm": harm,
                    "real_harm": bool(real),
                    "L1_rate": float(f1.mean()),
                    "L1_delay": float(np.median(a1[f1])) if f1.any() else np.nan,
                    "L2_rate": float(f2.mean()),
                    "L2_delay": float(np.median(a2[f2])) if f2.any() else np.nan,
                    "L3_rate": float(f3.mean()),
                    "L3_delay": float(np.median(a[f3])) if f3.any() else np.nan})
            print(f"  {tag:11s} g={gamma:.2f} harm={harm:+.3f} real={real!s:5s}  "
                  f"L1 {np.mean(a1>0):.2f}  L2 {np.mean(a2>0):.2f}  "
                  f"L3 " + "/".join(f"{np.mean(np.array(a3[l])>0):.2f}" for l in LAGS)
                  + f"  [{time.time()-t0:.0f}s]", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, "fallback_lag.csv"), index=False)
    print(f"\ntotal {time.time()-t0:.0f}s")
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
