"""Render a :class:`MonitorReport` as a card.

The layout is fixed; the content is not. Fields that were not supplied are shown as *not recorded*
rather than omitted, because a missing field is itself information: it says what the deployment did
not keep.
"""
from __future__ import annotations

import json

from .schema import MonitorReport

__all__ = ["to_markdown", "to_json"]

NA = "*not recorded*"


def _fmt(x, nd=4):
    if x is None:
        return NA
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, float):
        if x != x:
            return NA
        if abs(x) < 1e-3 and x != 0:
            return f"{x:.2e}"
        return f"{x:.{nd}g}"
    return str(x)


def to_markdown(r: MonitorReport) -> str:
    L = []
    a = L.append
    a(f"# Monitoring report — {r.level} · {r.spec['name']}")
    a("")
    a(f"Issued {r.issued}. Produced by the `report` package.")
    a("")

    a("## What this monitor reads, and what it cannot say")
    a("")
    a("| | |")
    a("|---|---|")
    a(f"| **Level** | {r.level} — {r.spec['name']} |")
    a(f"| **Reads** | {r.spec['reads']} |")
    a(f"| **May say** | {r.may_say} |")
    a(f"| **Cannot say** | **{r.cannot_say}** |")
    a(f"| **Needs** | {r.spec['needs']} |")
    a("")

    a("## The measurement")
    a("")
    a("| | |")
    a("|---|---|")
    a(f"| Statistic | {r.statistic_name} on {r.object_} |")
    a(f"| Inferential unit | {r.unit} |")
    a(f"| Permutations | {_fmt(r.n_permutations)} |")
    a(f"| Chart | {r.chart} |")
    a(f"| Alarm budget | {_fmt(r.alpha_per_stream)} per stream over {_fmt(r.n_looks)} looks |")
    a("")

    a("## The windows")
    a("")
    a("| window | span |")
    a("|---|---|")
    a(f"| reference | {r.reference.label()} |")
    a(f"| shadow | {r.shadow.label() if r.shadow else NA} |")
    a(f"| batch | {r.batch.label()} |")
    a("")

    a("## This look")
    a("")
    a("| | |")
    a("|---|---|")
    a(f"| statistic | {_fmt(r.result.statistic)} |")
    a(f"| p-value | {_fmt(r.result.p_value)} |")
    a(f"| chart value | {_fmt(r.result.chart_value)} |")
    a(f"| threshold | {_fmt(r.result.threshold)} |")
    if r.result.alarm is None:
        why = ("this card summarises a run; see the realised rate below"
               if "realised_rate" in r.diagnostics else "the run did not record an alarm")
        a(f"| **alarm** | — *{why}* |")
    else:
        a(f"| **alarm** | **{_fmt(r.result.alarm)}** |")
    if r.result.sides:
        a(f"| sides | " + ", ".join(f"{k} {_fmt(v)}" for k, v in r.result.sides.items()) + " |")
    if r.result.delay is not None:
        a(f"| median delay, among streams that alarmed | {_fmt(r.result.delay)} batches |")
    a("")

    if r.diagnostics:
        a("## Diagnostics")
        a("")
        for key, d in r.diagnostics.items():
            if not isinstance(d, dict) or not d:
                continue
            if d.get("computed") is False:
                a(f"- **{key}** — not computed: {d.get('reason', 'no data')}")
                continue
            a(f"- **{key}** — {d.get('reading', '')}")
            detail = {k: v for k, v in d.items() if k not in {"reading", "computed"}}
            if detail:
                parts = []
                for k, v in detail.items():
                    if isinstance(v, float) and 0 <= v <= 1 and ("rate" in k or "share" in k or k in {"input", "output"}):
                        parts.append(f"{k}={v:.1%}")
                    else:
                        parts.append(f"{k}={_fmt(v)}")
                a("  " + ", ".join(parts))
        a("")

    warns = r.warnings()
    if warns:
        a("## Warnings")
        a("")
        for w in warns:
            a(f"- {w}")
        a("")

    a("## What to do next")
    a("")
    if r.level in {"L1", "L2"}:
        a("1. Run the label-free checks above and use them to decide which admissions to label first.")
        a("2. Do not update the model on this alarm alone: at this level an alarm says nothing "
          "about whether the model is worse.")
    elif r.level == "L3":
        a("1. Check whether treatment practice moved in the same window before reading this as a "
          "model problem.")
        a("2. If practice is stable, treat the alarm as evidence of a problem and prioritise "
          "labeling.")
    else:
        a("1. Report the untreated count alongside the result; a null with a thin stratum is not a "
          "null.")
        a("2. Check positivity before any conclusion, and prefer a stratified presentation to a "
          "single counterfactual curve.")
    a("")
    return "\n".join(L)


def to_json(r: MonitorReport, indent: int = 2) -> str:
    return json.dumps(r.to_dict(), indent=indent, default=str)
