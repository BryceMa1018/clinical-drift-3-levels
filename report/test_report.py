"""Checks for the report package. Run with `python -m report.test_report`."""
from __future__ import annotations

import json

import pandas as pd

from . import MonitorReport, Result, Window, to_json, to_markdown
from .diagnostics import channel_shift, concentration, length_shift, positivity
from .from_run import from_summary_row, from_trace
from .schema import ReportError

FAILED = []


def check(name, fn):
    try:
        fn()
        print(f"  ok    {name}")
    except Exception as exc:                                   # noqa: BLE001
        FAILED.append((name, exc))
        print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")


def _base(**kw):
    d = dict(level="L2", object_="the risk trajectory", unit="patient",
             reference=Window("reference", "2017-01", "2019-12", n=242),
             shadow=Window("shadow", "2020-01", "2020-06", n=180),
             batch=Window("batch", n=100))
    d.update(kw)
    return MonitorReport(**d)


def t_valid():
    md = to_markdown(_base(result=Result(statistic=0.018, p_value=0.003,
                                         chart_value=6.1, threshold=5.4)))
    assert "L2" in md and "Cannot say" in md
    assert "**yes**" in md


def t_row_unit_rejected():
    try:
        _base(unit="hour")
    except ReportError as e:
        assert "row-level" in str(e) or "inadmissible" in str(e)
        return
    raise AssertionError("a row-level unit was accepted")


def t_l3_needs_shadow():
    try:
        MonitorReport(level="L3", object_="x", unit="patient",
                      reference=Window("reference", n=10), batch=Window("batch", n=10))
    except ReportError:
        return
    raise AssertionError("L3 was accepted without a shadow period")


def t_unknown_level():
    try:
        MonitorReport(level="L9", object_="x", unit="patient",
                      reference=Window("r"), batch=Window("b"))
    except ReportError:
        return
    raise AssertionError("an unknown level was accepted")


def t_trace_last_row():
    df = pd.DataFrame({"batch": [1, 2, 3], "statistic": [0.1, 0.2, 0.3],
                       "p_value": [0.5, 0.2, 0.01], "cusum": [0.0, 0.4, 6.2],
                       "threshold": [5.4, 5.4, 5.4]})
    rep = from_trace(df, "L2", object_="x", unit="patient",
                     reference=Window("r"), shadow=Window("s"), batch=Window("b"))
    assert rep.result.chart_value == 6.2 and rep.result.alarm is True


def t_summary_row():
    row = pd.Series({"h": 4.9, "alarm_rate": 0.12, "median_delay": 4.5})
    rep = from_summary_row(row, "L2", object_="x", unit="patient",
                           reference=Window("r"), shadow=Window("s"), batch=Window("b"))
    assert rep.result.threshold == 4.9 and rep.result.alarm is None
    assert any("realised_rate" == k for k in rep.diagnostics)


def t_json_roundtrip():
    rep = _base(result=Result(statistic=0.018, p_value=0.003))
    d = json.loads(to_json(rep))
    assert d["level"] == "L2" and d["cannot_say"]


def t_missing_fields_render():
    rep = _base()
    md = to_markdown(rep)
    assert "not recorded" in md


def t_diagnostics_degrade():
    assert concentration(None)["computed"] is False
    assert positivity({})["computed"] is False
    assert channel_shift({"input": 1.0})["computed"] is False
    assert length_shift([1, 2], [3, 4])["computed"] is False


def t_length_shift_real():
    out = length_shift(list(range(20, 80)), list(range(10, 40)))
    assert out["computed"] and out["moved"] and out["ratio"] < 1


def t_l4_warning_reads_positivity():
    rep = _base(level="L4", diagnostics={"positivity": {"computed": True,
                                                       "counts": {"top": 21, "mid": 140}}})
    w = " ".join(rep.warnings())
    assert "21" in w, w


def t_alarm_message_is_conditional():
    md = to_markdown(_base())
    assert "summarises a run" in md or "not recorded" in md


TESTS = [(k[2:], v) for k, v in sorted(globals().items()) if k.startswith("t_")]


def main():
    print(f"{len(TESTS)} checks")
    for name, fn in TESTS:
        check(name, fn)
    if FAILED:
        print(f"\n{len(FAILED)} failed")
        return 1
    print("\nall passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
