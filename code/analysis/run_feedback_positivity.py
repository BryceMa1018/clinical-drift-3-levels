"""How the untreated support is distributed across risk, as the model's influence grows.

The overall treated share says little: a steeper dependence redistributes treatment across the
risk range while leaving the total roughly constant. What matters for the counterfactual rung is
where the untreated patients remain, because those are the only patients from which the
untreated risk at a given score can be identified.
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
import run_ladder_l3_band as L3  # noqa: E402
import run_ladder_feedback as FB  # noqa: E402

OUT = os.path.join(HERE, "out")

os.makedirs(OUT, exist_ok=True)
SLOPES = (0.2, 0.6, 1.2, 1.8, 2.6)


def main():
    rng = np.random.default_rng(11)
    df = D.load_hourly()
    ctrl = df[df.role == "control"].copy()
    subj = ctrl.subject_id.unique().copy()
    rng.shuffle(subj)
    half = len(subj) // 2
    mon = ctrl[ctrl.subject_id.isin(set(subj[half:]))]
    tm = L3.patient_table(mon)

    q = np.quantile(tm.y_pred.to_numpy(float), [0.0, 2 / 3, 1.0])
    top = (tm.y_pred >= q[1]).to_numpy()
    rows = []
    for slope in SLOPES:
        d = FB.simulate(tm, (0.20, slope), rng, prevent=0.7)
        A = d.A.to_numpy()
        rows.append({"slope": slope,
                     "treated_overall": float(A.mean()),
                     "treated_top_tercile": float(A[top].mean()),
                     "untreated_overall": int((A == 0).sum()),
                     "untreated_top": int(((A == 0) & top).sum()),
                     "observed_top": float(d.y_true.to_numpy()[top].mean()),
                     "true_top": float(d.y0.to_numpy()[top].mean())})
        r = rows[-1]
        print(f"  slope={slope:.1f}  treated {r['treated_overall']:.2f} overall / "
              f"{r['treated_top_tercile']:.2f} top  |  untreated {r['untreated_overall']} "
              f"overall / {r['untreated_top']:3d} top  |  obs {r['observed_top']:.3f} "
              f"vs true {r['true_top']:.3f}", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "L_feedback_positivity.csv"), index=False)
    print("\n" + out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
