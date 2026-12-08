# Monitoring report — L1 · inputs

Issued 2026-12-07. Produced by the `report` package.

## What this monitor reads, and what it cannot say

| | |
|---|---|
| **Level** | L1 — inputs |
| **Reads** | the covariates X |
| **May say** | the data the model is shown has changed |
| **Cannot say** | **the model, and everything downstream of it** |
| **Needs** | no labels |

## The measurement

| | |
|---|---|
| Statistic | coverage-weighted MMD^2 on the 52-variable hourly trajectory |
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
| threshold | 4.19 |
| **alarm** | — *this card summarises a run; see the realised rate below* |
| median delay, among streams that alarmed | 0 batches |

## Diagnostics

- **concentration** — a handful of variables moved: a measurement change, and the variables above name it
  n_variables=52, n_significant=2, share=3.8%, leading=['potassium', 'sodium']
- **realised_rate** — 100.0% of streams alarmed at this threshold
  rate=100.0%

## What to do next

1. Run the label-free checks above and use them to decide which admissions to label first.
2. Do not update the model on this alarm alone: at this level an alarm says nothing about whether the model is worse.

