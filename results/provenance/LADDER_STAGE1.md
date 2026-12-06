# Monitoring ladder, stage 1 — four axes, four rungs

Status note, 2026-12-02. Reproducible from `analysis/` with the bundled Python; the longest
script runs in under four minutes.

## The shape of the result

The monitor you need is determined by *which part of the data-generating process has moved*, and
no rung can substitute for another.

| axis | what moves | only this rung sees it | a rung that misses it |
|---|---|---|---|
| covariate | `P(X)` | L1 input | — |
| score | `P(R)` | L2 score | L1 (0.05) |
| label process | `P(Y \| R)` | **L3 calibration (0.76)** | L1 (0.05), L2 (0.07) |
| feedback | decisions feed back into `Y` | **L4 counterfactual** | L3 fires at 1.00, and is wrong |

The fourth axis is no longer only a simulation. On the real cohort the risk score predicts
antibiotic treatment conditional on SOFA (coefficient 0.319, z = 30), treatment practice drifted
across eras (odds ratio 1.53, z = 6.4), and **the whole decline in the observed sepsis rate comes
from the treated subgroup while the untreated rate is statistically unchanged**. A model that was
never deployed still has its observed calibration confounded. The one caveat is that the
counterfactual monitor has no measurable power at a 1% event rate, so its silence on real data is
uninformative — that is stated wherever it matters below.

## Axes 1–3, measured, with intervals

Three monitors, eight scenarios, one protocol: a stream of 600 patients, ten looks, per-stream
false-alarm target 0.05. 100 streams per cell; brackets are Wilson intervals.

| scenario | ΔAUROC | ΔAUPRC | L1 input | L2 score | L3 calibration |
|---|---|---|---|---|---|
| null | 0.000 | 0.000 | 0.05 [0.02, 0.11] | 0.03 [0.01, 0.08] | 0.00 [0.00, 0.04] |
| temp → F | +0.001 | −0.000 | **1.00 [0.96, 1.00]** | 0.10 [0.06, 0.17] | 0.00 [0.00, 0.04] |
| chart delay 6 h | −0.090 | −0.117 | 1.00 [0.96, 1.00] | 1.00 [0.96, 1.00] | 0.04 [0.02, 0.10] |
| score ×1.5 | −0.026 | −0.091 | 0.05 [0.02, 0.11] | **1.00 [0.96, 1.00]** | **1.00 [0.96, 1.00]** |
| label process | −0.041 | **−0.189** | 0.05 [0.02, 0.11] | 0.07 [0.03, 0.14] | **0.76 [0.67, 0.83]** |
| 2017–19 | −0.070 | −0.198 | 0.54 [0.44, 0.63] | 0.12 [0.07, 0.20] | **0.84 [0.76, 0.90]** |
| GCS 50% | −0.089 | −0.078 | **1.00 [0.96, 1.00]** | **1.00 [0.96, 1.00]** | **0.01 [0.00, 0.05]** |
| 2020–22 | −0.112 | −0.238 | 0.76 [0.67, 0.83] | 1.00 [0.96, 1.00] | 1.00 [0.96, 1.00] |

The intervals separate the decisive pairs cleanly: on `label process` L3 is 0.76 [0.67, 0.83]
while the two distributional rungs top out at 0.11 and 0.14; on `GCS 50%` L3 is 0.01 [0.00, 0.05]
while both others are 1.00 [0.96, 1.00].

The intervals treat streams as independent, which is optimistic — the streams share a patient
pool — so they should be read as lower bounds on the uncertainty.

| | only it sees | it cannot see |
|---|---|---|
| L1 input | covariate shifts, including harmless ones | label process, score transform |
| L2 score | score transform | label process, 2017–19 |
| L3 calibration | **label process** | **GCS 50%**, chart delay |

**`label process`** halves the prevalence by flipping positive labels, leaving `X` and `R`
bit-for-bit unchanged. L1 and L2 compute identical kernel matrices and report the null rate. L3
fires on three streams in four. It costs 0.189 AUPRC, the second largest loss in the table, and
AUROC barely registers it (−0.041). This is an outcome-definition change — sepsis-2 to sepsis-3
criteria, a coding update, a change in when cultures are drawn.

**`GCS 50%`** is the counterweight: 0.089 AUROC lost, both distributional rungs catch it every
time, L3 essentially never fires. Calibration is a property of the marginal relation `R → Y`;
discrimination is a property of the joint.

**`temp → F`** remains the classic failure: harmless (+0.001 AUROC) and L1 fires in every stream.

## Axis 4: feedback

Semi-synthetic, in the form the reference paper uses. Real patients, real model, only the
treatment decision and its effect are simulated.

    A ~ Bern(pi(R, Z)),     pi increasing in the risk score  (clinician trust)
    Y(0) = the delivered label, read as the untreated potential outcome
    Y(1) = Y(0) with 70% of events prevented
    Y_obs = A*Y(1) + (1-A)*Y(0)

| scenario | treated | observed rate | true untreated rate | CF-AUROC | L3 observed | L4 counterfactual |
|---|---|---|---|---|---|---|
| no feedback | 0.10 | 0.094 | 0.100 | 0.800 | 0.00 | 0.00 |
| **feedback** | 0.51 | **0.039** | **0.100** | **0.800** | **1.00** | **0.00** |
| harm only | 0.10 | 0.047 | 0.050 | 0.762 | 0.90 | **0.93** |
| feedback + harm | 0.52 | 0.022 | 0.050 | 0.782 | 1.00 | **0.00** |

The second row is the point. Nothing about `X`, `R` or `Y(0)` changed — the counterfactual AUROC
is identical to four digits — and the observed event rate halves. L3 fires in every stream. It is
not detecting degradation; it is detecting the model's own effect on the data. L4 reads only
untreated patients, stays silent, and is right.

### The sweep

No true harm anywhere on the grid; every alarm is false by construction. Treatment efficacy `q`
against the trust slope `β`.

L3 false-alarm rate:

| β \ q | 0.3 | 0.5 | 0.7 | 0.9 |
|---|---|---|---|---|
| 0.2 | 0.00 | 0.00 | 0.70 | 1.00 |
| 0.6 | 0.07 | 0.40 | 1.00 | 1.00 |
| 1.2 | 0.00 | 1.00 | 1.00 | 1.00 |
| 1.8 | 0.10 | 0.53 | 1.00 | 1.00 |

**Efficacy dominates.** Once treatment prevents 70% of events, observed calibration breaks enough
that L3 fires in essentially every stream regardless of how strongly clinicians respond to the
score. The trust slope matters only in the middle of the range, and the non-monotone corners are
noise at 30 replications.

### Where the untreated patients go

| β | treated overall | treated top tercile | untreated overall | untreated top tercile | observed top | true top |
|---|---|---|---|---|---|---|
| 0.2 | 0.55 | 0.61 | 401 | **116** | 0.141 | 0.221 |
| 0.6 | 0.54 | 0.76 | 408 | 72 | 0.107 | 0.221 |
| 1.2 | 0.53 | 0.85 | 418 | 44 | 0.087 | 0.221 |
| 1.8 | 0.49 | 0.91 | 457 | 26 | 0.074 | 0.221 |
| 2.6 | 0.45 | 0.93 | 490 | **21** | 0.070 | 0.221 |

The overall untreated sample *grows* while the untreated sample in the top tercile falls by 82%.
Support does not vanish; it migrates to the low-risk patients, who are exactly the ones the model
does not act on. The counterfactual monitor keeps its overall sample and loses the part that
identifies the counterfactual where it matters.

This is the positivity caveat the reference paper states, arriving as a measurement.

### What axis 4 costs the correct rung

The last row of the axis-4 table is the price. When real counterfactual harm arrives alongside
feedback, L4 misses it (0.00 against 0.93 without feedback): the untreated patients that remain
sit in the low-risk terciles, where a halved event rate is a change of about 0.01 and the 0.02
tolerance band cannot resolve it.

So feedback has two consequences, not one:

1. **It breaks the naive rung.** L3 fires at 1.00 in both the third and fourth rows, one correct
   and one false. An alarm from that rung carries no information.
2. **It starves the correct rung.** L4 is right about the false alarm and then misses the real
   one, because the patients who identify the counterfactual are no longer untreated.

## Axis 4 on real treatment data

The simulation above assumes a treatment mechanism. With MIMIC-IV access the mechanism can be
measured instead, and the answer changes the argument in a useful way.

**The data.** Hourly SOFA from `mimiciv_derived.sofa` (357,055 rows, 9,976 stays, 98.3% match
within 24 h) and antibiotic starts from `mimiciv_derived.antibiotic` (13,018 events, 4,594 stays,
46% of stays treated within 24 h). Treatment is defined at the stay level: any antibiotic started
in the first 24 hours.

**The score predicts treatment, conditional on severity.** Cluster-robust logistic regression on
181,604 hourly rows:

| term | coef | se | z |
|---|---|---|---|
| intercept | −0.663 | 0.034 | −19.3 |
| logit(R) | **0.319** | 0.011 | **30.3** |
| SOFA | 0.146 | 0.010 | 15.0 |
| era test1 | 0.339 | 0.064 | 5.3 |
| era test2 | **0.423** | 0.066 | **6.4** |

Two things follow. The risk score is a strong predictor of who gets antibiotics even after
adjusting for severity. And **treatment practice itself drifted**: holding the score and SOFA
fixed, a stay in the last era has 1.53 times the odds of being treated as one in the reference
era. This is the confounding the counterfactual rung exists to remove, and it is measured rather
than assumed.

**The observed rate falls while the untreated rate does not.** Patient level, first eligible hour:

| era | n | treated | sepsis rate, all | sepsis rate, untreated |
|---|---|---|---|---|
| control | 1,776 | 0.414 | 0.1025 | 0.0144 |
| test1 | 1,440 | 0.445 | 0.0667 | 0.0075 |
| test2 | 1,351 | 0.452 | 0.0540 | 0.0067 |

**Decomposition of the change from control to the last era**, bootstrapped over stays:

| component | change | 95% CI |
|---|---|---|
| total | −0.0483 | [−0.0676, −0.0293] |
| composition (more patients treated) | +0.0060 | [+0.0002, +0.0117] |
| treated-rate (outcomes among the treated changed) | **−0.0500** | [−0.0677, −0.0320] |
| untreated-rate (the counterfactual) | −0.0042 | [−0.0094, +0.0014] |

**The entire decline is attributable to the treated subgroup.** Outcomes among treated patients
more than halved while treatment expanded; the untreated rate is statistically unchanged. A model
that was never deployed still has its observed calibration confounded, because the score selects
who is treated and treatment changed over a decade.

The obvious objection is that lower-risk patients were simply added to the treated group. They
were not: mean predicted risk within the treated group barely moved (0.617 to 0.595 across the two
extremes), and fitting each subgroup separately with the same covariates settles it.

| subgroup | n | events | era coefficient | z |
|---|---|---|---|---|
| treated, control vs test2 | 1,345 | 235 | **−0.859** | **−5.32** |
| untreated, control vs test2 | 1,782 | **20** | −0.577 | −1.08 |

Conditional on the risk score and SOFA, a treated patient in the last era has 0.42 times the odds
of a sepsis label as one in the reference era. That is a real change in the treated outcome
process, not a composition artefact. The untreated comparison has 20 events and cannot resolve
anything.

**The conclusion does not depend on how treatment is defined.** Repeating the whole analysis with
a fluid bolus and with the bundle (either antibiotics or a bolus), the extraction separating order
categories so that only `03-IV Fluid Bolus` counts as resuscitation — maintenance fluids, carrier
drips, antibiotic diluent and pre-ICU fluid are all excluded:

| definition | treated share, control → last era | treated component | untreated component | era among treated |
|---|---|---|---|---|
| antibiotics | 0.414 → 0.452 | **−0.0501** | −0.0043 | **−0.860 (z = −5.3)** |
| fluid bolus | 0.162 → **0.034** | −0.0058 | −0.0372 | −0.453 (z = −0.7) |
| bundle | 0.496 → 0.471 | **−0.0414** | −0.0035 | **−0.741 (z = −4.6)** |

The bundle reproduces the antibiotics result with a slightly attenuated coefficient; the component
attribution and the significance both survive. Fluid bolus on its own behaves differently, and the
reason is informative: **the two channels moved in opposite directions over the decade**. Antibiotic
use rose from 41% to 45% while fluid bolus use collapsed from 16% to 3%, so a fluid-only definition
puts most patients in the "untreated" arm and attributes the change to that arm instead.

That the treatment bundle's *composition* changed, not merely its intensity, is an argument for
measuring treatment rather than assuming it: a simulation that scaled a single `pi` would have
missed it entirely.

## Axis 4 in the imaging arm

The imaging cohort adds something the sepsis cohort cannot. Images and scores are frozen by
construction, so "the distribution channels are blind" is a fact rather than an inference: the
same array is passed to the monitor before and after.

The experiment already run for the imaging paper simulates a deployment in which treatment is
driven by the model's own score and resolves a fraction `q` of the true positives. A stratified
calibration-deviation statistic on 150-image windows, wrapped in a CUSUM:

| q | input MMD | output MMD | naive calibration | counterfactual |
|---|---|---|---|---|
| 0.50 | 3% | 0% | 37% | 7% |
| 0.75 | 3% | 0% | 67% | 7% |
| 1.00 | 3% | 0% | **100%** | **7%** |

The objective facts behind those numbers: the true AUROC is 0.856 and stays at 0.856, while the
observed AUROC falls to 0.786 and the observed prevalence from 4.4% to 2.5%. Nothing about the
model changed. The naive monitor fires on every stream; the counterfactual monitor sits at its
nominal rate.

Running the band martingale used throughout this note on the same construction:

| q | L3 observed | L4 counterfactual |
|---|---|---|
| 0.00 | 0.00 | 0.00 |
| 0.50 | 0.00 | 0.00 |
| 0.75 | 0.07 | 0.00 |
| 1.00 | **0.35** | **0.00** |

Same direction, much smaller magnitude, and the gap is explained by the band. At a prevalence of
4%, an absolute tolerance of 0.02 spans half the event rate, so the chart can only fire on a shift
larger than the phenomenon it is meant to detect. The stratified-deviation statistic, scaled by
the observed variation rather than by a fixed probability, does not carry that handicap.

Two things come out of the comparison. The qualitative claim — **under performativity the observed
monitor fires and the counterfactual monitor does not** — holds in both cohorts and under both
statistics. And the fixed band, already the weakest choice in the sepsis arm, is worse here: it is
not a property of the monitor but of the scale it is written on.


**L3 fires, L4 does not — and the second half of that sentence is not evidence.** Patient level,
streams of 600:

| era | L3 observed | L4 counterfactual |
|---|---|---|
| control | 0.00 | 0.00 |
| test1 | 0.87 | 0.00 |
| test2 | 1.00 | 0.00 |

It is tempting to read L4's silence as confirmation that the counterfactual was stable. **It is
not.** The untreated subgroup produces about twenty events across two eras and roughly 1,800
patients. At that rate the per-patient evidence for even a large relative shift is tiny: injecting
a 75% reduction in the untreated event rate (0.0067 to 0.0013) still fails to alarm in any stream,
because the total evidence is about 2.2 nats against a threshold of 3.0.

**This is the sharpest limitation the ladder has produced: the rung that removes the confounding
is the rung with the least data, and the confounding is strongest exactly where treatment is
commonest.** Estimating a counterfactual calibration curve at a 1% event rate needs an order of
magnitude more patients than this cohort provides, or a rate-scaled rather than an absolute
tolerance band.

So the real data establishes the confounding and its size, and shows L3 responding to it. It does
**not** show that the counterfactual was stable. That claim rests on the decomposition, which
measures the untreated rate directly, not on the monitor. The two are reported separately for
exactly this reason.

## What was built

| rung | watches | needs labels | needs treatment | test |
|---|---|---|---|---|
| L1 input | the 52-variable trajectory | no | no | kernel two-sample + CUSUM |
| L2 score | the predicted-risk trajectory | no | no | kernel two-sample + CUSUM |
| L3 calibration | the pair (R, Y) | **yes** | no | test martingale on a calibration curve |
| L4 counterfactual | (R, Y) on `A = 0` | yes | **yes** | the same martingale |

L3 follows the `A = 0` reading of the reference framework. A curve re-estimated on a sliding
window, `g_cur(R_t)`, is compared with a curve frozen at deployment, `g_ref(R_t)`, inside an
absolute band `c = 0.02`:

    dU = g_ref(R_t) + c        dL = g_ref(R_t) - c
    E_U = [g_cur^Y (1-g_cur)^(1-Y)] / [dU^Y (1-dU)^(1-Y)]   if g_cur > dU, else 1
    E_L = [g_cur^Y (1-g_cur)^(1-Y)] / [dL^Y (1-dL)^(1-Y)]   if g_cur < dL, else 1
    M   = (prod E_U + prod E_L)/2      alarm at 1/alpha

Both sides are test martingales, an average of martingales is a martingale, and Ville gives
`P(ever alarm) <= alpha` with no shadow stream and no ARL asymptotics.

## Four bugs found, all silent

1. **The lower-side likelihood ratio was inverted.** `E_L` had the band edge in the numerator, so
   on any stream where the model over-predicts the evidence accumulated with the wrong sign.
   Symptom: the realised mean log-evidence was negative while the model visibly over-predicted,
   impossible in expectation since `E[log E] = KL(mu || delta) >= 0`. Fixing it moved the era
   drifts from 0.00 to 0.84 and 1.00.
2. **A global rate is not a conditional curve.** An earlier version compared a global running
   event rate with an individual predicted risk; every high-risk patient then looked
   under-predicted.
3. **A threshold frozen on the stream is not a threshold.** The first L1/L2 run calibrated
   `mu, sd, h` on each scenario's own pool, so the monitor standardised against the drift it was
   meant to detect; every scenario came out at 0.02–0.09.
4. **Isotonic calibration breaks the guarantee.**

| calibrator | low-risk bin (R<0.02) | null false-alarm rate |
|---|---|---|
| isotonic | predicted 0.009, observed **0.035** | **0.245** |
| Platt (logistic on logit) | predicted 0.015, observed 0.034 | **0.050** |

Isotonic overfits the low-risk tail, the null then fails on held-out patients, and the monitor
alarms in a quarter of drift-free streams where the theorem promises 5%. **An anytime-valid
guarantee is only as good as the null it is evaluated against, and that null is estimated from a
finite reference set.**

A synthetic check confirms the implementation: with `Y ~ Bernoulli(R)` the false-alarm rate is
0.024 over 500 streams.

## How much data L3 needs

Uniform calibration shift on real patient scores, band 0.02, `alpha = 0.05`:

| shift \ patients | 200 | 400 | 800 |
|---|---|---|---|
| 0.00 | 0.00 | 0.08 | 0.04 |
| 0.02 | 0.04 | 0.00 | 0.04 |
| 0.04 | 0.00 | 0.04 | 0.16 |
| 0.06 | 0.00 | 0.24 | 0.60 |
| 0.10 | 0.36 | 0.92 | 1.00 |

L3 buys validity with an order of magnitude more data than L1/L2, and axis 4 takes part of it
back again.

## Open questions

1. **The band is a clinical choice, and the wrong one at low rates.** `c = 0.02` is absolute. At an
   untreated event rate near 1% the band is three times the entire event rate, which is why L4
   cannot detect even a 75% shift there. A relative band was tried and did not rescue it: the
   limitation is the event rate, not the band scale. Either the band becomes rate-dependent or L4
   needs an order of magnitude more patients in the untreated stratum.
2. **L4 has no measurable power on the real data.** Its silence across eras carries no evidence,
   and the note says so explicitly. The real-data claim rests on the decomposition instead.
3. **The intervals were checked and hold up.** A patient-level bootstrap — streams drawn with
   replacement so a patient can appear twice — reproduces every point estimate that matters:
   label process 0.76 against 0.77, the last era 1.00 against 0.97, the null 0.00 against 0.01.
   The one cell that moves is `GCS 50%` (0.01 against 0.09), which sits at zero and is uncertain
   under either method. The Wilson intervals in the main table are therefore not materially
   optimistic for the cells that carry the argument.
4. **The simulated treatment mechanism is assumed.** `pi` and the prevention rate are swept but
   not anchored. The real-data estimate replaces them for the sepsis arm: logit(R) coefficient
   0.319, era shift 0.423.
5. **`Y(0)` is taken to be the delivered label.** That is the standard semi-synthetic device, but
   it is an assumption and belongs in the limitations. On real data `Y(0)` is latent, which is why
   correctness can only be assessed in the simulation.
6. **The imaging arm** has not been brought into the ladder; it is the natural no-feedback
   negative control.

## Files

```
analysis/run_ladder_l1l2.py          L1, L2                    -> out/L12_ladder.csv
analysis/run_ladder_l3_band.py       L3                        -> out/L3_band.csv
analysis/run_ladder_axes.py          label process, score      -> out/L_axes.csv
analysis/run_ladder_feedback.py      axis 4, simulated         -> out/L_feedback.csv
analysis/run_feedback_sweep.py       efficacy x trust slope    -> out/L_feedback_sweep.csv
analysis/run_feedback_positivity.py  support by stratum        -> out/L_feedback_positivity.csv
analysis/run_real_axis4.py           axis 4, real treatment    -> out/real_*.csv
analysis/make_ladder_table.py        final table with Wilson   -> out/L_ladder_matrix_ci.csv
analysis/figures_ladder.py           -> figures/figl_stage1.pdf
analysis/figures_feedback.py         -> figures/figl_feedback.pdf
analysis/figures_sweep.py            -> figures/figl_sweep.pdf
analysis/figures_real.py             -> figures/figl_real.pdf
```

## Data prepared from MIMIC-IV

```
mimiciv_derived.sofa        hourly SOFA, vasopressor rates    357,055 rows
mimiciv_derived.antibiotic  antibiotic starts                  13,018 rows, 4,594 stays
mimiciv_icu.inputevents     crystalloid boluses                50,783 rows, 1,892 stays
```

All filtered to the 9,976 stays of the delivered cohort through a `tmp_stays` table. The fluid
extraction keeps `ordercategoryname` so that resuscitation can be separated from maintenance:

| category | rows | stays | median mL | used |
|---|---|---|---|---|
| 01-Drips | 28,865 | 3,320 | 15 | no, carrier |
| 02-Fluids (Crystalloids) | 16,783 | 5,619 | 250 | no, mostly maintenance |
| **03-IV Fluid Bolus** | **3,856** | **1,892** | **500** | **yes** |
| 08-Antibiotics (IV) | 2,926 | 727 | 100 | no, diluent |
| 16-Pre Admission/Non-ICU | 2,344 | 2,204 | 2,400 | no, before ICU |

Two pitfalls worth recording: the unit is stored as `mL`, not `ml`, and a naive join on `stay_id`
is ambiguous between `inputevents` and `icustays`, so both joins have to be written with explicit
`ON` clauses.

Not extracted: raw vasopressor infusions. The hourly SOFA already carries the four vasopressor
rates, so the cardiovascular component is covered.


