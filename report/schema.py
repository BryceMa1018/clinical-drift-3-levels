"""The monitoring report: what a deployment should hand to a reader after each look.

The report is not a fixed form. Which fields are required, what the card is entitled to say, and
what it must refuse to say all follow from the level of the monitor. A level-one card and a
level-four card share almost no fields beyond the statistic.

The one rule the schema enforces rather than suggests: a card carries the level it was issued at,
and the blind spot that level implies. A report without that pair is not interpretable, and
:class:`MonitorReport` will not render one.
"""
from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field, asdict
from typing import Any

__all__ = ["LEVELS", "MonitorReport", "ReportError"]

LEVELS = {
    "L1": dict(
        name="inputs",
        reads="the covariates X",
        blind="the model, and everything downstream of it",
        needs="no labels",
        reading="the data the model is shown has changed",
    ),
    "L2": dict(
        name="outputs",
        reads="the scores R",
        blind="whether the scores are right",
        needs="no labels",
        reading="the scores the model returns have changed",
    ),
    "L3": dict(
        name="observed calibration",
        reads="scores and outcomes (R, Y)",
        blind="practice drift: the outcome moves with the treatment as well as with the model",
        needs="labels, which arrive late",
        reading="the observed relationship between score and outcome has changed",
    ),
    "L4": dict(
        name="counterfactual calibration",
        reads="(R, Y) among the untreated",
        blind="anything, when too few patients are untreated to estimate from",
        needs="labels, a treatment variable, and positivity",
        reading="the model's calibration under a fixed policy has changed",
    ),
}


class ReportError(ValueError):
    """raised when a report would be uninterpretable"""


@dataclass
class Window:
    """one period of data: a reference, a shadow, or a batch"""
    role: str
    start: str | None = None
    end: str | None = None
    n: int | None = None
    note: str = ""

    def label(self) -> str:
        span = f"{self.start} to {self.end}" if self.start and self.end else self.start or ""
        size = f", n={self.n:,}" if self.n is not None else ""
        return f"{span}{size}" if span else (f"n={self.n:,}" if self.n is not None else self.role)


@dataclass
class Result:
    """one look"""
    statistic: float | None = None
    p_value: float | None = None
    chart_value: float | None = None
    threshold: float | None = None
    alarm: bool | None = None
    delay: float | None = None
    sides: dict[str, float] = field(default_factory=dict)


@dataclass
class MonitorReport:
    level: str
    object_: str
    unit: str
    reference: Window
    batch: Window
    shadow: Window | None = None
    statistic_name: str = "coverage-weighted MMD^2"
    chart: str = "one-sided CUSUM, k=0.5"
    n_permutations: int | None = None
    alpha_per_stream: float | None = None
    n_looks: int | None = None
    result: Result = field(default_factory=Result)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)
    issued: str = field(default_factory=lambda: _dt.date.today().isoformat())

    # ---------------------------------------------------------------- validation
    def __post_init__(self):
        if self.level not in LEVELS:
            raise ReportError(f"unknown level {self.level!r}; expected one of {list(LEVELS)}")
        if self.unit.lower() in {"row", "rows", "hour", "hours"}:
            raise ReportError(
                f"inferential unit {self.unit!r} is not admissible: a patient contributes many "
                "correlated rows, so a row-level permutation is exact for the wrong hypothesis. "
                "Use 'patient' or 'admission'.")
        if (self.result.alarm is None and self.result.chart_value is not None
                and self.result.threshold is not None):
            # a one-sided chart alarms when it exceeds the limit; a two-sided caller passes
            # `sides` and states the alarm itself, so this only fills the unambiguous case
            self.result.alarm = self.result.chart_value > self.result.threshold
        if self.level in {"L3", "L4"} and self.shadow is None:
            raise ReportError(
                f"{self.level} reports a threshold calibrated on a null distribution, and that null "
                "must come from a shadow period disjoint from the reference. Set `shadow=`.")

    # ---------------------------------------------------------------- derived text
    @property
    def spec(self) -> dict:
        return LEVELS[self.level]

    @property
    def cannot_say(self) -> str:
        return self.spec["blind"]

    @property
    def may_say(self) -> str:
        return self.spec["reading"]

    @property
    def needs(self) -> str:
        return self.spec["needs"]

    def warnings(self) -> list[str]:
        out = []
        if self.shadow is None:
            out.append("no shadow period recorded: the threshold has no documented null and the "
                       "alarm rate is not interpretable")
        if self.level == "L4":
            n_untreated = self.diagnostics.get("n_untreated")
            if n_untreated is None:
                counts = (self.diagnostics.get("positivity") or {}).get("counts") or {}
                if counts:
                    n_untreated = min(counts.values())
            if n_untreated is None:
                out.append("L4 without a recorded untreated count: positivity cannot be checked")
            elif n_untreated < 100:
                out.append(f"only {n_untreated} untreated admissions feed the counterfactual; "
                           "an alarm or a null here is weak evidence either way")
        if self.result.alarm and self.level in {"L1", "L2"}:
            out.append("alarm at this level is a change in the data, not evidence about the model")
        if self.result.alarm is False and self.level == "L4":
            out.append("a null at L4 may be an absence of untreated patients rather than an "
                       "absence of change")
        if self.n_permutations and self.n_permutations < 200:
            out.append(f"only {self.n_permutations} permutations: the resolution of the p-value is "
                       f"1/{self.n_permutations + 1}")
        return out

    def to_dict(self) -> dict:
        d = asdict(self)
        d["level_name"] = self.spec["name"]
        d["may_say"] = self.may_say
        d["cannot_say"] = self.cannot_say
        d["warnings"] = self.warnings()
        return d
