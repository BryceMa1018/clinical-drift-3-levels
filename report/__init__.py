"""The monitoring report.

A monitor produces a number. A report says what that number is entitled to mean, and what it is not.
Which fields are required and what the card may say both follow from the level at which the monitor
reads, so the same code renders a level-one card and a level-four card without a switch statement
in the calling project.

    from report import MonitorReport, Window, Result, to_markdown

    rep = MonitorReport(
        level="L2",
        object_="the hourly risk trajectory",
        unit="patient",
        reference=Window("reference", "2017-01", "2019-12", n=242),
        shadow=Window("shadow", "2020-01", "2020-06", n=180),
        batch=Window("batch", "2021-03", n=100),
        n_permutations=400, alpha_per_stream=0.01, n_looks=10,
        result=Result(statistic=0.0184, p_value=0.003, chart_value=6.1, threshold=5.4),
    )
    print(to_markdown(rep))

See `README.md` for the command line and `demo.py` for three cards built from the published tables.
"""
from .diagnostics import channel_shift, concentration, length_shift, positivity
from .from_run import from_summary_row, from_trace
from .render import to_json, to_markdown
from .schema import LEVELS, MonitorReport, ReportError, Result, Window

__all__ = [
    "LEVELS", "MonitorReport", "ReportError", "Result", "Window",
    "from_trace", "from_summary_row", "to_markdown", "to_json",
    "length_shift", "concentration", "channel_shift", "positivity",
]
__version__ = "1.0.0"
