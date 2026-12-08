# report

A monitor produces a number. A report says what that number is entitled to mean.

The package turns the output of a monitoring run into a card. It does not compute the monitor; it
takes what the run already produced and decides what may be said about it.

## The one rule

**A card carries the level at which the monitor reads, and the blind spot that level implies.**

Those two travel together or the report is not rendered. `MonitorReport` refuses a card whose level
is unknown, whose inferential unit is a row, or whose level needs a null distribution and has no
shadow period. The refusal is the point: a level-two alarm that is read as a statement about the
model is the mistake the papers are about, and the card is where that mistake is either prevented or
committed.

## Install and run

Nothing to install; it is a package inside this repository.

```bash
# one morning, from a per-look trace
python -m report --trace out/batches.csv --level L2 \
    --object "the hourly risk trajectory" --unit patient \
    --reference "2017-01,2019-12,n=242" --shadow "2020-01,2020-06,n=180" \
    --batch "n=100" --permutations 400 --alpha 0.01 --looks 10 \
    --out card.md

# a whole run, from a summary row
python -m report --summary results/tables/L12_ladder.csv --row 6 --level L2 \
    --alarm-rate 0.10 --out card.json --format json
```

From Python:

```python
from report import MonitorReport, Window, Result, to_markdown

rep = MonitorReport(
    level="L2", object_="the hourly risk trajectory", unit="patient",
    reference=Window("reference", "2017-01", "2019-12", n=242),
    shadow=Window("shadow", "2020-01", "2020-06", n=180),
    batch=Window("batch", n=100),
    n_permutations=400, alpha_per_stream=0.01, n_looks=10,
    result=Result(statistic=0.0184, p_value=0.003, chart_value=6.1, threshold=5.4),
)
print(to_markdown(rep))
```

## The four levels

| level | reads | may say | cannot say | needs |
|---|---|---|---|---|
| L1 | covariates `X` | the data the model is shown changed | anything about the model | no labels |
| L2 | scores `R` | the scores changed | whether they are right | no labels |
| L3 | `(R, Y)` | the observed score-outcome relation changed | that the model degraded, if practice moved | labels |
| L4 | `(R, Y)` among the untreated | the model's calibration under a fixed policy changed | anything, if too few are untreated | labels, treatment, positivity |

The `may say` and `cannot say` columns are not boilerplate. They are generated from the level, so a
caller cannot claim more than the level supports by forgetting a field.

## Missing fields are shown, not hidden

A field the run did not record is printed as *not recorded*. That is information: it says what the
deployment did not keep. The card also distinguishes a **look** (one batch, from a trace) from a
**run** (a rate over replications, from a summary row); in the second case the alarm field is not
applicable and says so.

## The label-free diagnostics

Four checks run the morning after an alarm, before outcomes arrive, and decide which batch to label first.

| function | question | input |
|---|---|---|
| `length_shift` | did the observation window move? | two arrays of stay lengths |
| `concentration` | is the change in a few variables or all of them? | a per-variable table with adjusted p-values |
| `channel_shift` | did the scores move as much as the inputs? | two statistics, one per channel |
| `positivity` | is there enough untreated data for L4? | untreated counts by stratum |

None is a verdict. Each returns a plain dictionary with a `reading` string, so a report can carry it
whether or not the raw data was available.

## Files

```
schema.py       MonitorReport, Window, Result, and the level table
from_run.py     build a card from a trace or from a summary row
diagnostics.py  the four label-free checks
render.py       markdown and json
cli.py          the command line
demo.py         four cards built from this paper's tables
examples/       the rendered cards
```

Run `python -m report.demo` to regenerate `examples/`. Three of the four cards use the published
tables unchanged; the level-four card uses a synthetic trace and says so.
