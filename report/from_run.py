"""Build a report from what a run actually wrote.

Two shapes cover almost everything. A *trace* has one row per look and gives the current look
directly. A *summary* has one row per stream and gives the operating characteristics instead: the
alarm rate over replications, the median delay, the threshold. The trace produces a card for one
morning; the summary produces a card for the run as a whole.

Column names vary between projects, so both readers accept a mapping and otherwise guess from a
list of conventional names.
"""
from __future__ import annotations

import pandas as pd

from .schema import MonitorReport, Result, Window

__all__ = ["from_trace", "from_summary_row"]

TRACE = {
    "batch": ["batch", "look", "b"],
    "statistic": ["statistic", "mmd2", "value", "stat"],
    "p_value": ["p_value", "p", "pval", "p_perm"],
    "chart_value": ["cusum", "chart_value", "s", "martingale"],
    "threshold": ["threshold", "limit", "h"],
    "alarm": ["alarm", "fired", "exceed", "reject"],
}

SUMMARY = {
    "threshold": ["h", "threshold", "limit"],
    "alarm_rate": ["alarm_rate", "false_alarm_rate", "detect_rate", "rate"],
    "delay": ["median_delay", "delay_median", "delay"],
    "auroc_change": ["d_auroc", "delta_auroc"],
}


def _pick(frame: pd.DataFrame, candidates: list[str]):
    for c in candidates:
        if c in frame.columns:
            return c
    return None


def from_trace(frame: pd.DataFrame, level: str, *, object_: str, unit: str,
               reference: Window, batch: Window, shadow: Window | None = None,
               statistic_name: str = "coverage-weighted MMD^2",
               chart: str = "one-sided CUSUM, k=0.5",
               n_permutations: int | None = None,
               alpha_per_stream: float | None = None,
               n_looks: int | None = None,
               diagnostics: dict | None = None) -> MonitorReport:
    """a card for the most recent look in a per-batch trace"""
    if frame is None or len(frame) == 0:
        raise ValueError("empty trace")
    last = frame.iloc[-1]
    col = {k: _pick(frame, v) for k, v in TRACE.items()}
    res = Result(
        statistic=float(last[col["statistic"]]) if col["statistic"] else None,
        p_value=float(last[col["p_value"]]) if col["p_value"] else None,
        chart_value=float(last[col["chart_value"]]) if col["chart_value"] else None,
        threshold=float(last[col["threshold"]]) if col["threshold"] else None,
    )
    if col["alarm"]:
        res.alarm = bool(last[col["alarm"]])
    elif res.chart_value is not None and res.threshold is not None:
        res.alarm = res.chart_value > res.threshold
    return MonitorReport(level=level, object_=object_, unit=unit, reference=reference,
                         batch=batch, shadow=shadow, statistic_name=statistic_name, chart=chart,
                         n_permutations=n_permutations, alpha_per_stream=alpha_per_stream,
                         n_looks=n_looks, result=res, diagnostics=diagnostics or {})


def from_summary_row(row: pd.Series, level: str, *, object_: str, unit: str,
                     reference: Window, batch: Window, shadow: Window | None = None,
                     statistic_name: str = "coverage-weighted MMD^2",
                     chart: str = "one-sided CUSUM, k=0.5",
                     n_permutations: int | None = None,
                     alpha_per_stream: float | None = None,
                     n_looks: int | None = None,
                     diagnostics: dict | None = None,
                     alarm_rate: float | None = None) -> MonitorReport:
    """a card for a whole run, from a summary row rather than a trace.

    The row does not describe one morning; it describes what happened across replications at a
    fixed threshold. So the card reports the threshold and the realised rate instead of an alarm,
    and `result.statistic` is left unrecorded.
    """
    col = {k: _pick(pd.DataFrame([row]), v) for k, v in SUMMARY.items()}
    res = Result(
        threshold=float(row[col["threshold"]]) if col["threshold"] else None,
        delay=float(row[col["delay"]]) if col["delay"] else None,
    )
    rate = alarm_rate
    if rate is None and col["alarm_rate"]:
        rate = float(row[col["alarm_rate"]])
    diag = dict(diagnostics or {})
    if rate is not None:
        diag["realised_rate"] = {"computed": True, "rate": rate,
                                 "reading": f"{rate:.1%} of streams alarmed at this threshold"}
    return MonitorReport(level=level, object_=object_, unit=unit, reference=reference,
                         batch=batch, shadow=shadow, statistic_name=statistic_name, chart=chart,
                         n_permutations=n_permutations, alpha_per_stream=alpha_per_stream,
                         n_looks=n_looks, result=res, diagnostics=diag)
