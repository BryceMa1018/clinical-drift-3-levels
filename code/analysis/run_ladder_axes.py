"""Two more drift axes, so that each rung of the ladder owns one of them.

The stage-1 matrix had every scenario moving the inputs, so L1 won every row. These two
constructs add the missing axes:

  label process   X and R are untouched; only Y changes. This is what happens when an outcome
                  definition or an ascertainment rule changes --- sepsis-2 to sepsis-3 criteria,
                  a coding update, a change in when cultures are drawn. No monitor that reads
                  only X or only R can see it by construction; only a rung that reads Y can.

  score transform R is multiplied by 1.5 and Y is untouched. Every ranking metric is exactly
                  invariant under a monotone transform, so AUROC and AUPRC do not move at all,
                  while calibration is destroyed and any threshold-based decision changes.
                  This is harm that discrimination metrics cannot express.

Both are cheap: no re-scoring, only columns of the delivered frame are edited.
"""
from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "MMD"))
sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")

from analysis import data as D  # noqa: E402
import run_ladder_l1l2 as L12  # noqa: E402
import run_ladder_l3_band as L3  # noqa: E402

OUT = os.path.join(HERE, "out")

os.makedirs(OUT, exist_ok=True)
ALPHA = 0.05
REPS_L12 = 100
REPS_L3 = 100


# ------------------------------------------------------------------ constructs
def label_process_shift(frame, rng, flip_share=0.5):
    """flip a share of the positive patients to negative; X and R untouched"""
    tab = frame[frame.evaluation_eligible & frame.y_true.notna()]
    anchor = tab.sort_values(["stay_id", "hr"]).groupby("stay_id", sort=False).first()
    pos = anchor.loc[anchor.y_true == 1, "subject_id"].unique()
    pick = rng.choice(pos, size=int(round(flip_share * len(pos))), replace=False)
    d = frame.copy()
    d.loc[d.subject_id.isin(set(pick)), "y_true"] = 0.0
    return d


def score_transform(frame, factor=1.5):
    """monotone rescaling of the predicted risk; X and Y untouched"""
    d = frame.copy()
    d["y_pred"] = np.clip(d.y_pred.to_numpy(float) * factor, 0.0, 1.0)
    return d


def harm(frame):
    """ranking metrics on the patient-level anchor table"""
    tab = L3.patient_table(frame)
    y = tab.y_true.to_numpy(int)
    r = tab.y_pred.to_numpy(float)
    if y.sum() == 0 or y.sum() == len(y):
        return {"auroc": np.nan, "auprc": np.nan, "prevalence": float(y.mean())}
    return {"auroc": float(roc_auc_score(y, r)),
            "auprc": float(average_precision_score(y, r)),
            "prevalence": float(y.mean())}


# ------------------------------------------------------------------ evaluation
def eval_l3(tab, ref_curve, rng, reps=REPS_L3):
    alarms, delays = [], []
    for _ in range(reps):
        idx = rng.choice(len(tab), size=min(L3.STREAM, int(0.85 * len(tab))), replace=False)
        st = tab.iloc[idx]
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
    fit_ids = set(subj[:half])
    fit = ctrl[ctrl.subject_id.isin(fit_ids)]
    mon = ctrl[ctrl.subject_id.isin(set(subj[half:]))]

    ref_ids = list(fit_ids)
    rng.shuffle(ref_ids)
    ref = ctrl[ctrl.subject_id.isin(set(ref_ids[:200]))]

    tf = L3.patient_table(fit)
    ref_curve = L3.fit_curve(tf.y_pred.to_numpy(), tf.y_true.to_numpy())

    # use the whole control cohort: a 220-patient pool leaves too few observations for the
    # per-patient evidence to accumulate (KL is about 0.008 per patient for a halved
    # prevalence, so 300 patients fall just short of the log(1/alpha) = 3.0 threshold)
    pool_ids = mon.subject_id.unique().copy()
    rng.shuffle(pool_ids)
    pool = mon[mon.subject_id.isin(set(pool_ids[:800]))]

    scen = {
        "null (control)": (pool, "constructed"),
        "label process": (label_process_shift(pool, rng), "constructed"),
        "score x1.5": (score_transform(pool), "constructed"),
    }
    print("scenarios built\n", flush=True)

    # frozen L1/L2 threshold, calibrated once on the drift-free pool
    idx0 = L12.build_index(ref, pool)
    frozen = {}
    for ch in L12.CHANNELS:
        K, ia, ip = idx0[ch]
        frozen[ch] = L12.calibrate(K, ia, ip, rng)
    print("thresholds frozen\n", flush=True)

    rows = []
    for name, (frame, _) in scen.items():
        h = harm(frame)
        idx = L12.build_index(ref, frame)
        rec = {"scenario": name, **h}
        for ch in L12.CHANNELS:
            K, ia, ip = idx[ch]
            mu, sd, thr = frozen[ch]
            rate, delay = L12.evaluate(K, ia, ip, mu, sd, thr, rng)
            rec[L12.TAGS[ch]] = rate
            rec[L12.TAGS[ch] + "_delay"] = delay
        tab = L3.patient_table(frame)
        rate, delay = eval_l3(tab, ref_curve, rng)
        rec["L3 cal"] = rate
        rec["L3 cal_delay"] = delay
        rows.append(rec)
        print(f"  {name:16s} AUROC={h['auroc']:.3f} AUPRC={h['auprc']:.3f} "
              f"prev={h['prevalence']:.3f}  "
              f"L1={rec['L1 input']:.2f} L2={rec['L2 score']:.2f} L3={rec['L3 cal']:.2f}",
              flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "L_axes.csv"), index=False)
    print("\n" + out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
