"""The diagnostics that need no labels.

These are the three checks a reader can run the morning after an alarm, before any outcome has
arrived: did the observation window move, is the change concentrated in a few variables or spread
across all of them, and did the scores move as much as the inputs. None of them is a verdict; they
decide which batch to label first.

Everything here returns plain dictionaries so that a report can carry them whether or not the raw
data was available.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["length_shift", "concentration", "channel_shift", "positivity"]


def length_shift(reference_lengths, batch_lengths, max_report=6) -> dict:
    """has the observation window moved? A length change is not a covariate change."""
    ref = np.asarray(reference_lengths, dtype=float)
    bat = np.asarray(batch_lengths, dtype=float)
    if ref.size < 5 or bat.size < 5:
        return {"computed": False, "reason": "too few admissions in one of the windows"}
    try:
        from scipy.stats import ks_2samp
        stat, p = ks_2samp(ref, bat)
    except Exception:                                    # scipy absent
        stat, p = float("nan"), float("nan")
    ratio = float(np.median(bat) / np.median(ref))
    moved = (p == p) and (p < 0.05)
    return {
        "computed": True,
        "ks_statistic": float(stat),
        "p_value": float(p),
        "median_reference": float(np.median(ref)),
        "median_batch": float(np.median(bat)),
        "ratio": ratio,
        "moved": bool(moved),
        "reading": ("the observation window moved; a statistic computed on padded rows would "
                    "report this as a covariate change"
                    if moved else "the observation window is stable"),
    }


def concentration(variables: pd.DataFrame, alpha: float = 0.05,
                  p_col: str = "p_adjusted", name_col: str = "feature", top: int = 5) -> dict:
    """is the change concentrated in a few variables, or spread across all of them?"""
    if variables is None or len(variables) == 0:
        return {"computed": False, "reason": "no per-variable table"}
    if p_col not in variables.columns:
        return {"computed": False, "reason": f"no {p_col!r} column"}
    sig = variables[variables[p_col] <= alpha]
    names = list(sig[name_col]) if name_col in variables.columns else []
    return {
        "computed": True,
        "n_variables": int(len(variables)),
        "n_significant": int(len(sig)),
        "share": float(len(sig) / len(variables)),
        "leading": names[:top],
        "reading": ("a handful of variables moved: a measurement change, and the variables above "
                    "name it" if 0 < len(sig) <= max(2, len(variables) // 5) else
                    "nothing survives correction" if len(sig) == 0 else
                    "many variables moved at once: usually a change in case mix"),
    }


def channel_shift(statistic_by_channel: dict) -> dict:
    """did the scores move as much as the inputs? The two channels answer different questions."""
    s = {k: float(v) for k, v in (statistic_by_channel or {}).items() if v is not None}
    if len(s) < 2:
        return {"computed": False, "reason": "need at least two channels"}
    inp = s.get("input", s.get("static"))
    out = s.get("output")
    if inp is None or out is None:
        return {"computed": False, "reason": "input and output channels both required"}
    if out < 0.5 * inp:
        reading = ("the inputs moved and the scores did not: a change the model has absorbed")
    elif inp < 0.5 * out:
        reading = ("the scores moved more than the inputs: the model is responding to something "
                   "the inputs do not show")
    else:
        reading = "the two channels moved together"
    return {"computed": True, "input": inp, "output": out, "ratio": out / inp if inp else None,
            "reading": reading}


def positivity(untreated_counts: dict, min_n: int = 100) -> dict:
    """can the counterfactual level be estimated at all? Treatment removes the patients whose
    outcomes identify it, and it removes most of them where the model is most active."""
    counts = {k: int(v) for k, v in (untreated_counts or {}).items() if v is not None}
    if not counts:
        return {"computed": False, "reason": "no untreated counts"}
    low = [k for k, v in counts.items() if v < min_n]
    return {
        "computed": True,
        "counts": counts,
        "thin": low,
        "reading": ("every stratum has enough untreated admissions to estimate from"
                    if not low else
                    f"{len(low)} stratum/strata fall below {min_n} untreated admissions; a null "
                    "there may be an absence of data rather than an absence of change"),
    }
