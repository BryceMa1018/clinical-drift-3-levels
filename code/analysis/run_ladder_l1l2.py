"""L1 and L2 on the same patient streams as L3, so the ladder shares one protocol.

L1 watches the input trajectory, L2 the predicted-score trajectory. Both are kernel two-sample
tests against a frozen reference set, wrapped in the CUSUM of the paper. The threshold is
calibrated once on drift-free shadow streams and then frozen, so a scenario's alarm rate is
comparable with L3's: the probability of at least one alarm during a stream of ten batches.

Batches are 30 patients; a stream is ten batches, i.e. the same 300 patients L3 sees.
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
sys.path.insert(0, os.path.join(ROOT, "MMD"))
sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")

from mmd_ts.kernels import l2_kernel  # noqa: E402

from analysis import channels as C  # noqa: E402
from analysis import data as D  # noqa: E402
from analysis import scoring as S  # noqa: E402
from analysis.run_injection import apply_shift  # noqa: E402

OUT = os.path.join(HERE, "out")

os.makedirs(OUT, exist_ok=True)
ALPHA = 0.05
BATCH = 60
N_BATCH = 10
N_CAL = 400
N_REP = 100
K_ALLOW = 0.5
CHANNELS = ("dynamic", "output")
TAGS = {"dynamic": "L1 input", "output": "L2 score"}


def gram(P):
    single = all(len(t) == 1 for t, _ in P.patients)
    K, _ = l2_kernel(P, window=C.WINDOW, coverage_power=0.0 if single else 4.0)
    return K


def mmd2_block(K, ia, ib):
    A = K[np.ix_(ia, ia)].copy()
    B = K[np.ix_(ib, ib)].copy()
    AB = K[np.ix_(ia, ib)]
    n1, n2 = len(ia), len(ib)
    np.fill_diagonal(A, 0.0)
    np.fill_diagonal(B, 0.0)
    return (A.sum() / (n1 * (n1 - 1.0)) + B.sum() / (n2 * (n2 - 1.0))
            - 2.0 * AB.sum() / (n1 * n2))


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


def build_index(ref_df, pool_df):
    """one Patients object over reference + pool, and the index split"""
    comb = pd.concat([ref_df, pool_df], ignore_index=True)
    built, _ = C.build({"all": comb}, want=CHANNELS)
    ref_set = set(ref_df.stay_id.astype("int64"))
    out = {}
    for ch, P in built["all"].items():
        ids = np.asarray([int(a) for a in P.admissions])
        ia = np.flatnonzero([i in ref_set for i in ids])
        ip = np.flatnonzero([i not in ref_set for i in ids])
        out[ch] = (gram(P), ia, ip)
    return out


def run_cusum(ts, mu, sd, h):
    s = 0.0
    for t, v in enumerate(ts):
        s = max(0.0, s + (v - mu) / sd - K_ALLOW)
        if s > h:
            return t
    return None


def calibrate(K, ia, ip, rng):
    draw = lambda: mmd2_block(K, ia, rng.choice(ip, BATCH, replace=False))
    cal = np.array([[draw() for _ in range(N_BATCH)] for _ in range(N_CAL)])
    mu, sd = float(cal.mean()), float(cal.std() + 1e-12)
    z = (cal - mu) / sd
    acc = np.zeros(z.shape[0])
    cs = np.zeros_like(z)
    for t in range(z.shape[1]):
        acc = np.maximum(0.0, acc + z[:, t] - K_ALLOW)
        cs[:, t] = acc
    return mu, sd, float(np.quantile(cs.max(axis=1), 1 - ALPHA))


def evaluate(K, ia, ip, mu, sd, h, rng):
    alarms, delays = [], []
    for _ in range(N_REP):
        ts = [mmd2_block(K, ia, rng.choice(ip, BATCH, replace=False))
              for _ in range(N_BATCH)]
        t = run_cusum(ts, mu, sd, h)
        alarms.append(t is not None)
        if t is not None:
            delays.append(t)
    return float(np.mean(alarms)), (float(np.median(delays)) if delays else np.nan)


def main():
    t0 = time.time()
    df = D.load_hourly()
    ctrl = df[df.role == "control"].copy()
    subj = ctrl.subject_id.unique().copy()
    rng = np.random.default_rng(11)
    rng.shuffle(subj)
    half = len(subj) // 2
    fit_ids = set(subj[:half])
    mon = ctrl[ctrl.subject_id.isin(set(subj[half:]))]

    # reference: 200 stays from the fit half
    ref_ids = list(fit_ids)
    rng.shuffle(ref_ids)
    ref = ctrl[ctrl.subject_id.isin(set(ref_ids[:200]))]
    print(f"reference {ref.stay_id.nunique()} stays  [{time.time()-t0:.0f}s]", flush=True)

    pool_ids = mon.subject_id.unique().copy()
    rng.shuffle(pool_ids)
    pdev = mon[mon.subject_id.isin(set(pool_ids[:600]))]

    scen = {"null (control)": mon, "2017-19": df[df.role == "test1"],
            "2020-22": df[df.role == "test2"]}
    for kind, level, tag in (("temp_fahrenheit", 0.0, "temp -> F"),
                             ("gcs_default", 0.5, "GCS 50%"),
                             ("chart_delay", 0.0, "chart delay 6h")):
        scen[tag] = rescore(perturb(pdev, kind, level, rng))
        print(f"   rescored {tag}  [{time.time()-t0:.0f}s]", flush=True)

    # freeze the threshold on the drift-free pool: a deployed monitor calibrates once, on data
    # it believes is in control, and then never re-standardises on the stream it is watching
    ids = mon.stay_id.unique()
    if len(ids) > 800:
        ids = rng.choice(ids, 800, replace=False)
    null_frame = mon[mon.stay_id.isin(set(ids))]
    idx0 = build_index(ref, null_frame)
    frozen = {}
    for ch in CHANNELS:
        K, ia, ip = idx0[ch]
        frozen[ch] = calibrate(K, ia, ip, rng)
        print(f"  frozen threshold {TAGS[ch]}: mu={frozen[ch][0]:.6f} "
              f"sd={frozen[ch][1]:.6f} h={frozen[ch][2]:.2f}", flush=True)

    rows = []
    for name, frame in scen.items():
        ids = frame.stay_id.unique()
        if len(ids) > 800:
            pick = rng.choice(ids, 800, replace=False)
            frame = frame[frame.stay_id.isin(set(pick))]
        idx = build_index(ref, frame)
        for ch in CHANNELS:
            K, ia, ip = idx[ch]
            mu, sd, h = frozen[ch]
            rate, delay = evaluate(K, ia, ip, mu, sd, h, rng)
            rows.append({"scenario": name, "channel": TAGS[ch], "h": h,
                         "alarm_rate": rate, "median_delay": delay})
            print(f"  {name:18s} {TAGS[ch]:8s} h={h:.2f} alarm={rate:.2f} "
                  f"delay={delay:.0f}  [{time.time()-t0:.0f}s]", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "L12_ladder.csv"), index=False)
    print("\n" + out.round(3).to_string(index=False))
    print(f"\ntotal {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
