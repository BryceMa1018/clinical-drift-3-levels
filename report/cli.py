"""generate a monitoring report from a run

    python -m report --trace out/batches.csv --level L2 --out card.md
    python -m report --summary out/streams.csv --row 0 --level L3 --out card.json --format json

Both modes print to stdout when --out is omitted, so the card can be piped.
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from .from_run import from_summary_row, from_trace
from .render import to_json, to_markdown
from .schema import MonitorReport, Window


def _window(text: str, role: str):
    if not text:
        return Window(role)
    parts = text.split(",")
    start = parts[0] or None
    end = parts[1] if len(parts) > 1 else None
    n = None
    for p in parts[2:]:
        p = p.strip()
        if p.startswith("n="):
            try:
                n = int(p[2:])
            except ValueError:
                pass
    return Window(role, start=start, end=end, n=n)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="report", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--trace", help="CSV with one row per look")
    src.add_argument("--summary", help="CSV with one row per stream")
    ap.add_argument("--row", type=int, default=0, help="which summary row (default 0)")
    ap.add_argument("--level", required=True, choices=["L1", "L2", "L3", "L4"])
    ap.add_argument("--object", default="the 52-variable hourly trajectory",
                    help="what the statistic was computed on")
    ap.add_argument("--channel", default="input", choices=["input", "output", "calibration"])
    ap.add_argument("--unit", default="patient", help="inferential unit")
    ap.add_argument("--statistic", default="coverage-weighted MMD^2")
    ap.add_argument("--chart", default="one-sided CUSUM, k=0.5")
    ap.add_argument("--reference", default="", help="start,end[,n=...]")
    ap.add_argument("--shadow", default="", help="start,end[,n=...]")
    ap.add_argument("--batch", default="", help="start,end[,n=...]")
    ap.add_argument("--permutations", type=int, default=None)
    ap.add_argument("--alpha", type=float, default=None, help="per-stream alarm budget")
    ap.add_argument("--looks", type=int, default=None)
    ap.add_argument("--alarm-rate", type=float, default=None,
                    help="realised rate, when the summary row carries several")
    ap.add_argument("--out", default=None)
    ap.add_argument("--format", default="md", choices=["md", "json"])
    a = ap.parse_args(argv)

    common = dict(object_=a.object, unit=a.unit,
                  reference=_window(a.reference, "reference"),
                  shadow=_window(a.shadow, "shadow") if a.shadow else None,
                  batch=_window(a.batch, "batch"),
                  statistic_name=a.statistic, chart=a.chart,
                  n_permutations=a.permutations, alpha_per_stream=a.alpha,
                  n_looks=a.looks)

    if a.trace:
        rep = from_trace(pd.read_csv(a.trace), a.level, **common)
    else:
        frame = pd.read_csv(a.summary)
        if a.row >= len(frame):
            sys.exit(f"row {a.row} out of range: {len(frame)} rows")
        rep = from_summary_row(frame.iloc[a.row], a.level, alarm_rate=a.alarm_rate, **common)

    text = to_json(rep) if a.format == "json" else to_markdown(rep)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
        print(f"wrote {a.out}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
