"""Three cards built from the published result tables.

Nothing here is simulated except the last card, which exists to exercise the per-look path. The
numbers are the ones in the paper: the ladder table, the sequential table, and the level-three
summary.

    python -m report.demo
"""
from __future__ import annotations

import os

import pandas as pd

from . import diagnostics as dx
from .from_run import from_summary_row
from .render import to_markdown
from .schema import MonitorReport, Result, Window

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
P3 = os.path.join(ROOT, "results", "tables")
P2 = os.path.join(os.path.dirname(ROOT), "paper2_drift_not_harm", "results", "tables")


def _read(path):
    return pd.read_csv(path) if os.path.exists(path) else None


def card_l1():
    """GCS set to 50%: the inputs move, and the score barely does."""
    steps = _read(os.path.join(P3, "L12_ladder.csv"))
    variables = _read(os.path.join(P2, "C_variables.csv"))
    row = steps[(steps.scenario == "GCS 50%") & (steps.channel == "L1 input")].iloc[0]
    rep = from_summary_row(
        row, "L1", object_="the 52-variable hourly trajectory", unit="patient",
        reference=Window("reference", "2017-01", "2019-12", n=242),
        shadow=Window("shadow", "2020-01", "2020-06", n=180),
        batch=Window("batch", n=100),
        n_permutations=400, alpha_per_stream=0.05, n_looks=10,
        diagnostics={"concentration": dx.concentration(variables)},
    )
    return rep


def card_l2():
    """Temperature in Fahrenheit: a 100% input alarm and a 10% score alarm on the same batch."""
    steps = _read(os.path.join(P3, "L12_ladder.csv"))
    row = steps[(steps.scenario == "temp -> F") & (steps.channel == "L2 score")].iloc[0]
    inp = float(steps[(steps.scenario == "temp -> F") & (steps.channel == "L1 input")]
                .iloc[0].alarm_rate)
    out = float(row.alarm_rate)
    rep = from_summary_row(
        row, "L2", object_="the one-dimensional risk trajectory", unit="patient",
        reference=Window("reference", "2017-01", "2019-12", n=242),
        shadow=Window("shadow", "2020-01", "2020-06", n=180),
        batch=Window("batch", n=100),
        n_permutations=400, alpha_per_stream=0.05, n_looks=10,
        diagnostics={"channel_shift (alarm rates)": dx.channel_shift(
            {"input": inp, "output": out})},
    )
    return rep


def card_l3():
    """2020-22: the only two alarms are on the lower side, which is why the chart is two-sided."""
    summary = _read(os.path.join(P3, "L3_summary.csv"))
    row = summary[summary.scenario == "2020-22"].iloc[0]
    rep = from_summary_row(
        row, "L3", object_="the calibration curve (score against observed rate)", unit="patient",
        reference=Window("reference", "2017-01", "2019-12", n=242),
        shadow=Window("shadow", "2020-01", "2020-06", n=180),
        batch=Window("batch", n=150),
        alpha_per_stream=0.05, n_looks=10,
        chart="two-sided band martingale, c=0.02",
    )
    rep.result.sides = {"upper": float(row.side_upper), "lower": float(row.side_lower)}
    rep.diagnostics["sides"] = {
        "computed": True,
        "reading": ("every alarm came from the lower side: the observed event rate fell below the "
                    "reference curve, which a one-sided upper chart would never have reported"
                    if row.side_lower > 0 and row.side_upper == 0 else
                    "alarms on both sides, or none"),
    }
    return rep


def card_l4():
    """A synthetic trace, to exercise the per-look path and the positivity warning."""
    from .from_run import from_trace
    trace = pd.DataFrame({
        "batch": range(1, 11),
        "statistic": [0.004, 0.006, 0.003, 0.009, 0.011, 0.008, 0.007, 0.010, 0.006, 0.007],
        "p_value": [0.31, 0.18, 0.44, 0.07, 0.04, 0.11, 0.16, 0.05, 0.22, 0.19],
        "cusum": [0.0, 0.0, 0.0, 0.3, 0.9, 0.6, 0.2, 0.8, 0.0, 0.0],
        "threshold": [5.4] * 10,
    })
    rep = from_trace(
        trace, "L4", object_="the calibration curve among the untreated", unit="patient",
        reference=Window("reference", "2017-01", "2019-12", n=242),
        shadow=Window("shadow", "2020-01", "2020-06", n=180),
        batch=Window("batch", n=100),
        alpha_per_stream=0.01, n_looks=10,
        chart="two-sided band martingale, c=0.02",
        diagnostics={"positivity": dx.positivity({"top tercile": 21, "middle tercile": 140,
                                                  "bottom tercile": 329})},
    )
    rep.result.statistic = 0.0
    rep.extra["note"] = "synthetic trace; demonstrates the per-look path only"
    return rep


CARDS = {"L1": card_l1, "L2": card_l2, "L3": card_l3, "L4": card_l4}


def main():
    out = os.path.join(HERE, "examples")
    os.makedirs(out, exist_ok=True)
    for key, build in CARDS.items():
        rep = build()
        text = to_markdown(rep)
        path = os.path.join(out, f"card_{key}.md")
        with open(path, "w", encoding="utf-8") as f:
            f.write(text + "\n")
        print(f"{key}: {path}")
    print("\n" + to_markdown(CARDS["L1"]()))


if __name__ == "__main__":
    main()
