# What each drift monitor can and cannot see

Code, results and manuscript.

**Target.** Journal of the Royal Statistical Society, Series C. Manuscript in preparation, 16 pages.

## What the paper shows

* A label-process shift that leaves inputs and scores bit-for-bit unchanged is invisible to both distributional monitors (0.05 and 0.07) and caught by calibration in 0.76 of streams.
* A shift costing 0.089 AUROC is caught by both distributional monitors in every stream and by calibration in 0.01.
* The risk score predicts who receives antibiotics (0.319, z = 30.3) and treatment practice drifted (odds ratio 1.53), so a model that was never deployed has its observed calibration confounded by practice.
* The level that removes the confounding is the level with the least data: twenty untreated events across two eras cannot detect a 75% reduction in their event rate.

## What is in this repository

| `manuscript/` | main.tex, main.pdf, fig_pipeline.tex, fig_monitor.tex |
| `code/analysis/` | all analysis code and the figure scripts |
| `code/imaging/` | the performativity experiment on chest radiography |
| `code/mmd_ts/` | the ragged-trajectory MMD library (vendored) |
| `data/` | documentation, split lists and the SQL; no patient data |
| `results/tables/` | the tables the manuscript cites |
| `results/figures/` | the five figures including the schematic |

## What is not in this repository

**No patient data.** Every dataset behind this paper is either credentialed or released under a
data use agreement, and none of it can be redistributed here. The frozen model, the derived
delivery table and the preprocessing statistics are also derived from that data and are excluded.
`data/README.md` says exactly what is needed, where to get it, and where to put it. The SQL that
builds the extract is in `data/sql/`.

The aggregate result tables in `results/` carry every number the paper reports, so the numbers can
be checked without the data even though the pipeline cannot be re-run without it.

## Reproducing

With the data in place as `data/README.md` describes:

```bash
python verify_data.py                 # reports what is present and what is missing
python code/analysis/run_ladder_l1l2.py      # levels 1 and 2 over eight scenarios
python code/analysis/run_ladder_l3_band.py      # level 3, the band martingale
python code/analysis/run_ladder_samplesize.py      # power against cohort size
python code/analysis/run_real_axis4.py      # the real treatment data
python code/analysis/run_real_decomposition.py      # the treated/untreated decomposition
python code/analysis/figures_vantage.py      # the schematic figure
python code/analysis/figures_real.py      # the real-data figure
```

See `REPRODUCING.md` for the map from each table and figure to the script and inputs that produce
it.

## Licence

Code is released under the MIT licence (`LICENSE`). The manuscript, the figures and the tables are
copyright the author; cite the paper if you use them. The underlying datasets keep their own terms
and are not covered by this repository's licence.

## Citation

See `CITATION.cff`.
