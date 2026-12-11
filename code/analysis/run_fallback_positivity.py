"""What the fourth level loses when the untreated patients thin out.

Level four reads the outcome among patients who were not treated. Treatment removes exactly the
patients whose outcomes identify the counterfactual, and it removes them where the model is most
active, so the level's power is bounded by a positivity condition that is measurable rather than
assumed.

The experiment subsamples the untreated patients of the late era to a fraction rho of those
available and re-runs the same band martingale against the untreated reference curve. At rho = 1
the level has every untreated patient the cohort offers; as rho falls it degrades towards the level
three monitor, which reads everyone and is confounded.

Design note. Varying rho changes the pool the six hundred rows are drawn from, not the length
of the stream, so the resulting curve is not a power curve in the untreated-sample size and
does not fall monotonically. Only the two band settings at full rho are used in the paper; the
rest of the table is kept because it is what the script produced.

Writes ``out/fallback_positivity.csv``.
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

import run_real_axis4 as R  # noqa: E402
import run_ladder_l3_band as LB  # noqa: E402

OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)

RHOS = (1.00, 0.50, 0.20, 0.10, 0.05)
DELTA = 0.02        # absolute lift in the untreated event rate
BAND = 0.005        # a band narrow enough that the monitor is not blind by construction
N_SUB = 4
REPS = 30


def rung(tab, ref, rng, band, reps=REPS):
    """the same martingale as run_rung, with the tolerance as an argument"""
    alarms = []
    n = min(600, int(0.85 * len(tab)))
    for _ in range(reps):
        idx = rng.choice(len(tab), size=n, replace=False)
        st = tab.iloc[idx]
        cU, cL = LB.band_paths(st.y_pred.to_numpy(), st.y_true.to_numpy(int), ref, band=band)
        a, _ = LB.first_alarm(cU, cL)
        alarms.append(a is not None)
    return float(np.mean(alarms))


def main():
    t0 = time.time()
    rng = np.random.default_rng(31)
    e = R.build()
    ctrl = e[e.role == "control"]
    g4 = LB.fit_curve(ctrl.loc[ctrl.treated == 0, "y_pred"].to_numpy(),
                      ctrl.loc[ctrl.treated == 0, "y_true"].to_numpy(int))
    late = e[e.role == "test2"]
    unt = late[late.treated == 0]
    print(f"late era: {len(late)} rows, {len(unt)} untreated, "
          f"{int(unt.y_true.sum())} untreated events", flush=True)

    def lift(df, rng):
        """open a counterfactual gap: some untreated patients who were negative become positive"""
        d = df.copy()
        y = d.y_true.to_numpy().astype(int).copy()
        flip = (y == 0) & (rng.random(len(y)) < DELTA)
        y[flip] = 1
        d["y_true"] = y
        return d

    rows = []
    for rho in RHOS:
        null, power = [], []
        for s in range(N_SUB):
            sub = unt if rho >= 1.0 else unt.sample(frac=rho, random_state=1000 + s)
            if len(sub) < 200:
                continue
            null.append(rung(sub, g4, np.random.default_rng(2000 + s), BAND))
            sig = lift(sub, np.random.default_rng(3000 + s))
            power.append(rung(sig, g4, np.random.default_rng(4000 + s), BAND))
        null = [x for x in null if np.isfinite(x)]
        power = [x for x in power if np.isfinite(x)]
        rows.append({"rho": rho,
                     "rows": int(len(unt) * rho),
                     "events": int(unt.y_true.sum() * rho),
                     "size": float(np.mean(null)) if null else np.nan,
                     "power": float(np.mean(power)) if power else np.nan,
                     "power_sd": float(np.std(power, ddof=1)) if len(power) > 1 else np.nan,
                     "n_sub": len(power)})
        print(f"  rho={rho:.2f}  events={rows[-1]['events']:4d}  "
              f"size={rows[-1]['size']:.2f}  power={rows[-1]['power']:.2f}  "
              f"[{time.time()-t0:.0f}s]", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "fallback_positivity.csv"), index=False)
    print("\n" + out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
