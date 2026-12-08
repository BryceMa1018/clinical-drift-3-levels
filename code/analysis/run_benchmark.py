"""The detector benchmark: six functionals, one representation, one permutation scheme.

What is held fixed
------------------
The unit (one row per admission, aggregated to a per-patient summary), the permutation null
(labels permuted over admissions of the pooled sample), the level of the test, and the batches.

What varies
-----------
Only the functional T(reference, batch). A comparison of detectors is uninterpretable if the
representation changes with the detector, because a difference could then be attributable to
either. The curve representation enters as a separate, labelled row so that what the functional
representation buys can be read off rather than assumed.

Accumulation is fixed at "one statistic per look", with none: the sequential axis is a separate
experiment in ``run_charts.py``.

Output: ``out/benchmark.csv``, one row per (perturbation, detector, draw).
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

OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)

N_REF = 300
N_BAT = 300
N_PERM = 200
ALPHA = 0.05
N_DRAWS = 20
SEED = 77001

PLAN = [
    ("none", 0.0, "no change"),
    ("gcs_default", 0.25, "GCS 25%"),
    ("gcs_default", 0.50, "GCS 50%"),
    ("gcs_default", 0.75, "GCS 75%"),
    ("gcs_default", 1.00, "GCS 100%"),
    ("temp_fahrenheit", 0.0, "temp -> F"),
    ("noise", 0.35, "noise"),
    ("labs_all_missing", 0.0, "labs missing"),
    ("chart_delay", 0.0, "chart delay"),
    ("label_prior", 0.0, "label prior"),
]


# ---------------------------------------------------------------- representation
def summarise(frame, cols):
    """one row per admission: the mean of each dynamic feature over its observed hours"""
    g = frame.groupby(["subject_id", "stay_id"], sort=False)[cols].mean()
    return g.reset_index()


def matrix(summary, cols, fill, mu=None, sd=None):
    """impute with the reference column median, then standardise on the reference.

    A column that is empty everywhere in the reference has no median; it is filled with zero and
    becomes constant, which every functional here handles (the statistic is zero for that column).
    """
    x = summary[cols].to_numpy(dtype=float)
    x = np.where(np.isfinite(x), x, fill)
    if mu is not None:
        x = (x - mu) / sd
    return x


# ---------------------------------------------------------------- functionals
def mmd(A, B):
    """biased MMD^2 with an RBF kernel, bandwidth from the pooled median heuristic"""
    Z = np.vstack([A, B])
    sq = np.sum((Z[:, None, :] - Z[None, :, :]) ** 2, axis=-1)
    off = sq[np.triu_indices_from(sq, k=1)]
    med = float(np.median(off)) if off.size else 1.0
    K = np.exp(-sq / max(med, 1e-12))
    n, m = len(A), len(B)
    return float(K[:n, :n].sum() / n ** 2 + K[n:, n:].sum() / m ** 2
                 - 2 * K[:n, n:].sum() / (n * m))


def ks_max(A, B):
    from scipy.stats import ks_2samp
    stats = [ks_2samp(A[:, j], B[:, j]).statistic for j in range(A.shape[1])]
    return float(np.max(stats)) if stats else 0.0


def psi(A, B, bins=10):
    total = 0.0
    for j in range(A.shape[1]):
        a, b = A[:, j], B[:, j]
        edges = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)))
        if len(edges) < 3:
            continue
        pa, _ = np.histogram(a, bins=edges)
        pb, _ = np.histogram(b, bins=edges)
        pa = np.clip(pa / max(pa.sum(), 1), 1e-6, None)
        pb = np.clip(pb / max(pb.sum(), 1), 1e-6, None)
        total += float(np.sum((pb - pa) * np.log(pb / pa)))
    return total


def c2st(A, B, seed=0, n_pca=10):
    """a discriminator, two-fold cross-fitted on both groups.

    Training on one group and scoring the other overfits at this sample size and rejects a true
    null almost always: with 52 features and 300 admissions the classifier separates noise. Both
    groups are therefore split, the classifier is fitted on one half of each and scored on the
    other, and the feature space is reduced to a few principal components first. Under the null the
    held-out AUC is then about 0.5.
    """
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(seed)
    ia, ib = rng.permutation(len(A)), rng.permutation(len(B))
    a1, a2 = ia[: len(A) // 2], ia[len(A) // 2:]
    b1, b2 = ib[: len(B) // 2], ib[len(B) // 2:]

    Z = np.vstack([A, B])
    k = min(n_pca, Z.shape[1], len(Z) - 1)
    pca = PCA(n_components=k, random_state=0).fit(Z)
    Xa, Xb = pca.transform(A), pca.transform(B)

    Xtr = np.vstack([Xa[a1], Xb[b1]])
    ytr = np.r_[np.zeros(len(a1)), np.ones(len(b1))]
    Xte = np.vstack([Xa[a2], Xb[b2]])
    yte = np.r_[np.zeros(len(a2)), np.ones(len(b2))]
    clf = LogisticRegression(max_iter=500, C=0.1).fit(Xtr, ytr)
    return float(roc_auc_score(yte, clf.predict_proba(Xte)[:, 1]))


DETECTORS = {"mmd": mmd, "ks_max": ks_max, "psi": psi, "c2st": c2st}  # mmd uses the gram path



def gram_from(Z, scale=1.0):
    sq = np.sum((Z[:, None, :] - Z[None, :, :]) ** 2, axis=-1)
    off = sq[np.triu_indices_from(sq, k=1)]
    med = float(np.median(off)) if off.size else 1.0
    return np.exp(-scale * sq / max(med, 1e-12))


def mmd_gram(K, ia, ib):
    n, m = len(ia), len(ib)
    return float(K[np.ix_(ia, ia)].sum() / n ** 2 + K[np.ix_(ib, ib)].sum() / m ** 2
                 - 2 * K[np.ix_(ia, ib)].sum() / (n * m))


def pvalue_mmd(K, n, rng, perms=N_PERM):
    idx = np.arange(K.shape[0])
    obs = mmd_gram(K, idx[:n], idx[n:])
    hits = 0
    for _ in range(perms):
        q = rng.permutation(idx)
        if mmd_gram(K, q[:n], q[n:]) >= obs:
            hits += 1
    return (hits + 1) / (perms + 1), obs


# ---------------------------------------------------------------- the test
def pvalue(Z, n_ref, fn, rng, perms=N_PERM):
    """permute admission labels in the pooled sample, recompute, compare"""
    obs = fn(Z[:n_ref], Z[n_ref:])
    hits = 0
    idx = np.arange(len(Z))
    for _ in range(perms):
        p = rng.permutation(idx)
        if fn(Z[p[:n_ref]], Z[p[n_ref:]]) >= obs:
            hits += 1
    return (hits + 1) / (perms + 1), obs


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    cols = D.dynamic_columns()
    df = D.load_hourly()
    control = df[df.role == "control"].copy()
    subjects = control.subject_id.unique().copy()
    rng.shuffle(subjects)
    half = len(subjects) // 2
    ref_frame = control[control.subject_id.isin(set(subjects[:half]))]
    base_frame = control[control.subject_id.isin(set(subjects[half:]))]

    ref_sum = summarise(ref_frame, cols)
    ref_raw = ref_sum[cols].to_numpy(dtype=float)
    fill = np.nan_to_num(np.nanmedian(ref_raw, axis=0), nan=0.0)
    mu = np.nan_to_num(np.nanmean(ref_raw, axis=0), nan=0.0)
    sd = np.nan_to_num(np.nanstd(ref_raw, axis=0), nan=0.0)
    sd[sd < 1e-9] = 1.0
    X_ref = matrix(ref_sum, cols, fill, mu, sd)
    print(f"reference {len(X_ref)} admissions | batch pool {base_frame.stay_id.nunique()}",
          flush=True)

    rows = []
    for kind, level, tag in PLAN:
        t1 = time.time()
        shifted = L3.perturb(base_frame, kind, level, rng)
        X_bat_all = matrix(summarise(shifted, cols), cols, fill, mu, sd)
        n = min(N_REF, len(X_ref), len(X_bat_all))

        for draw in range(N_DRAWS):
            a = rng.choice(len(X_ref), n, replace=False)
            b = rng.choice(len(X_bat_all), n, replace=False)
            Z = np.vstack([X_ref[a], X_bat_all[b]])
            K = gram_from(Z)
            p, obs = pvalue_mmd(K, n, rng)
            rows.append(dict(perturbation=tag, detector="mmd", draw=draw, n=n,
                             statistic=obs, p_value=p, detect=p <= ALPHA))
            for name, fn in DETECTORS.items():
                if name == "mmd":
                    continue
                p, obs = pvalue(Z, n, fn, rng)
                rows.append(dict(perturbation=tag, detector=name, draw=draw, n=n,
                                 statistic=obs, p_value=p, detect=p <= ALPHA))
        print(f"  {tag:14s} {time.time()-t1:5.0f}s", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "benchmark.csv"), index=False)
    summary = out.groupby(["perturbation", "detector"]).agg(
        detect=("detect", "mean"), p_median=("p_value", "median")).reset_index()
    summary.to_csv(os.path.join(OUT, "benchmark_summary.csv"), index=False)
    print(f"\ntotal {time.time()-t0:.0f}s")
    print(summary.pivot(index="perturbation", columns="detector", values="detect").round(2)
          .to_string())


if __name__ == "__main__":
    main()
