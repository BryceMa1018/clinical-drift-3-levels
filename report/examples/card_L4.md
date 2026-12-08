# Monitoring report — L4 · counterfactual calibration

Issued 2026-12-07. Produced by the `report` package.

## What this monitor reads, and what it cannot say

| | |
|---|---|
| **Level** | L4 — counterfactual calibration |
| **Reads** | (R, Y) among the untreated |
| **May say** | the model's calibration under a fixed policy has changed |
| **Cannot say** | **anything, when too few patients are untreated to estimate from** |
| **Needs** | labels, a treatment variable, and positivity |

## The measurement

| | |
|---|---|
| Statistic | coverage-weighted MMD^2 on the calibration curve among the untreated |
| Inferential unit | patient |
| Permutations | *not recorded* |
| Chart | two-sided band martingale, c=0.02 |
| Alarm budget | 0.01 per stream over 10 looks |

## The windows

| window | span |
|---|---|
| reference | 2017-01 to 2019-12, n=242 |
| shadow | 2020-01 to 2020-06, n=180 |
| batch | n=100 |

## This look

| | |
|---|---|
| statistic | 0 |
| p-value | 0.19 |
| chart value | 0 |
| threshold | 5.4 |
| **alarm** | **no** |

## Diagnostics

- **positivity** — 1 stratum/strata fall below 100 untreated admissions; a null there may be an absence of data rather than an absence of change
  counts={'top tercile': 21, 'middle tercile': 140, 'bottom tercile': 329}, thin=['top tercile']

## Warnings

- only 21 untreated admissions feed the counterfactual; an alarm or a null here is weak evidence either way
- a null at L4 may be an absence of untreated patients rather than an absence of change

## What to do next

1. Report the untreated count alongside the result; a null with a thin stratum is not a null.
2. Check positivity before any conclusion, and prefer a stratified presentation to a single counterfactual curve.

