# Monitoring report — L2 · outputs

Issued 2026-12-07. Produced by the `report` package.

## What this monitor reads, and what it cannot say

| | |
|---|---|
| **Level** | L2 — outputs |
| **Reads** | the scores R |
| **May say** | the scores the model returns have changed |
| **Cannot say** | **whether the scores are right** |
| **Needs** | no labels |

## The measurement

| | |
|---|---|
| Statistic | coverage-weighted MMD^2 on the one-dimensional risk trajectory |
| Inferential unit | patient |
| Permutations | 400 |
| Chart | one-sided CUSUM, k=0.5 |
| Alarm budget | 0.05 per stream over 10 looks |

## The windows

| window | span |
|---|---|
| reference | 2017-01 to 2019-12, n=242 |
| shadow | 2020-01 to 2020-06, n=180 |
| batch | n=100 |

## This look

| | |
|---|---|
| statistic | *not recorded* |
| p-value | *not recorded* |
| chart value | *not recorded* |
| threshold | 4.923 |
| **alarm** | — *this card summarises a run; see the realised rate below* |
| median delay, among streams that alarmed | 4.5 batches |

## Diagnostics

- **channel_shift (alarm rates)** — the inputs moved and the scores did not: a change the model has absorbed
  input=100.0%, output=10.0%, ratio=0.1
- **realised_rate** — 10.0% of streams alarmed at this threshold
  rate=10.0%

## What to do next

1. Run the label-free checks above and use them to decide which admissions to label first.
2. Do not update the model on this alarm alone: at this level an alarm says nothing about whether the model is worse.

