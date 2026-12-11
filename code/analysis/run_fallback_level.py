"""Is a lower level a usable stand-in for a higher one?

Two questions, both answered from data already produced.

First, when one level fires, does the other? The benchmark of the web appendix evaluates both
levels on the same draw, so the agreement between them is a contingency table rather than a
correlation: how often does level two fire among the draws where level one did, and the other way
round.

Second, how well does each level's reading rank the harm? The injected shifts of the companion
paper carry a measured change in AUROC for each, so the rank correlation between the monitor and
the harm can be computed at each level, over all shifts and within a shift family.

Writes ``out/fallback_level.csv`` and ``out/fallback_rank.csv``.
"""
from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")

OUT = os.path.join(HERE, "out")
BENCH = os.path.join(OUT, "benchmark_all.csv")
P2_TABLES = r"D:\drift_monitoring\paper2_drift_not_harm\results\tables"


def confusion():
    d = pd.read_csv(BENCH, keep_default_na=False)
    wide = (d[d.detector.isin(["mmd"])]
            .pivot_table(index=["perturbation", "draw"], columns="level", values="detect"))
    wide = wide.dropna()
    rows = []
    for pert, g in wide.groupby(level=0):
        l1 = g["L1"].astype(bool)
        l2 = g["L2"].astype(bool)
        both = int((l1 & l2).sum())
        a = int((l1 & ~l2).sum())
        b = int((~l1 & l2).sum())
        c = int((~l1 & ~l2).sum())
        n = both + a + b + c
        rows.append({
            "perturbation": pert, "draws": n,
            "L1_rate": (both + a) / n, "L2_rate": (both + b) / n,
            "both": both, "L1_only": a, "L2_only": b, "neither": c,
            "P_L2_given_L1": both / (both + a) if both + a else np.nan,
            "P_L1_given_L2": both / (both + b) if both + b else np.nan})
    return pd.DataFrame(rows)


def ranks():
    dist = pd.read_csv(os.path.join(P2_TABLES, "I_distance.csv"))
    inj = pd.read_csv(os.path.join(P2_TABLES, "I_injection.csv"))
    m = inj.merge(dist.drop(columns=["kind", "level"]), on="shift", how="left")
    m = m[m["shift"] != "none"].copy()
    m["harm"] = -m["d_auroc"]

    fam = {"gcs_default_25": "gcs", "gcs_default_50": "gcs",
           "gcs_default_75": "gcs", "gcs_default_100": "gcs",
           "noise_10": "noise", "noise_35": "noise"}
    rows = []
    for chan, level in (("dynamic_mmd2", "L1"), ("output_mmd2", "L2")):
        r, p = spearmanr(m[chan], m["harm"])
        rows.append({"scope": "all shifts", "level": level, "n": len(m),
                     "spearman": r, "p": p})
        for name in ("gcs", "noise"):
            sub = m[m["shift"].map(fam) == name]
            if len(sub) >= 3:
                rr, pp = spearmanr(sub[chan], sub["harm"])
                rows.append({"scope": f"within {name}", "level": level,
                             "n": len(sub), "spearman": rr, "p": pp})
    ladder = os.path.join(P2_TABLES, "family_ladder.csv")
    if os.path.exists(ladder):
        L = pd.read_csv(ladder)
        L["harm"] = -L["d_auroc"]
        for chan, level in (("dynamic_mmd2", "L1"), ("output_mmd2", "L2")):
            rr, pp = spearmanr(L[chan], L["harm"])
            rows.append({"scope": "within gcs (ten levels)", "level": level,
                         "n": len(L), "spearman": rr, "p": pp})
    return pd.DataFrame(rows)


def main():
    os.makedirs(OUT, exist_ok=True)
    c = confusion()
    c.to_csv(os.path.join(OUT, "fallback_level.csv"), index=False)
    print("=== when one level fires, does the other? (20 draws per cell) ===")
    print(c.round(2).to_string(index=False))
    print("\n=== rank correlation with harm, by level ===")
    r = ranks()
    r.to_csv(os.path.join(OUT, "fallback_rank.csv"), index=False)
    print(r.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
