# Monitoring report — L3 · observed calibration

Issued 2026-12-07. Produced by the `report` package.

## What this monitor reads, and what it cannot say

| | |
|---|---|
| **Level** | L3 — observed calibration |
| **Reads** | scores and outcomes (R, Y) |
| **May say** | the observed relationship between score and outcome has changed |
| **Cannot say** | **practice drift: the outcome moves with the treatment as well as with the model** |
| **Needs** | labels, which arrive late |

## The measurement

| | |
|---|---|
| Statistic | coverage-weighted MMD^2 on the calibration curve (score against observed rate) |
| Inferential unit | patient |
| Permutations | *not recorded* |
| Chart | two-sided band martingale, c=0.02 |
| Alarm budget | 0.05 per stream over 10 looks |

## The windows

| window | span |
|---|---|
| reference | 2017-01 to 2019-12, n=242 |
| shadow | 2020-01 to 2020-06, n=180 |
| batch | n=150 |

## This look

| | |
|---|---|
| statistic | *not recorded* |
| p-value | *not recorded* |
| chart value | *not recorded* |
| threshold | *not recorded* |
| **alarm** | — *this card summarises a run; see the realised rate below* |
| sides | upper 0, lower 2 |
| median delay, among streams that alarmed | 287.5 batches |

## Diagnostics

- **realised_rate** — 5.0% of streams alarmed at this threshold
  rate=5.0%
- **sides** — every alarm came from the lower side: the observed event rate fell below the reference curve, which a one-sided upper chart would never have reported

## What to do next

1. Check whether treatment practice moved in the same window before reading this as a model problem.
2. If practice is stable, treat the alarm as evidence of a problem and prioritise labeling.

