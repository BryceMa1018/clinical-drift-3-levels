# Paper 2 — What each drift monitor can and cannot see

Companion to the submission in `../paper_jbi/` (the audit). This one asks what the audit leaves
open: if a distance is not the right object, what is, and what does the alternative cost.

## Build

```
pdflatex main.tex
pdflatex main.tex
```

16 pages, 5{,}309 body words, 5 figures, 5 tables, 22 references, no errors, no undefined
references, no overfull boxes.

## Format

Laid out for **Biometrics**: centred title block, rule, unnumbered `Summary` of about 290 words,
italic key words, numbered sections, author-year citations through `natbib`, alphabetical
references, and a Supplementary Materials section before the acknowledgements.

The official `biometrics.cls` is not bundled with this repository. The layout above reproduces the
house style closely enough for review; before submission, drop the preamble block in favour of the
class file from the IBS site and re-check the float placement. Nothing in the body depends on the
class.

## The two schematics

Both are drawn rather than computed; the numbers live in the tables.

| file | what it shows | how it is made |
|---|---|---|
| `fig_pipeline.tex` | where each level taps the deployment, and the feedback arc | TikZ, `\input` inside the figure |
| `../analysis/figures/figs_monitor.pdf` | the tolerance band and the accumulating evidence | `../analysis/figures_schematic.py` |

## What it argues

Four levels of information (inputs, outputs, observed calibration, counterfactual calibration)
against four axes of change (covariates, scores, outcome process, feedback). The levels are
complementary rather than ordered, and the level that removes confounding is the level with the
least data.

Every number comes from the scripts in `../analysis/`; nothing is transcribed by hand.

| exhibit | source |
|---|---|
| Table 1, Figure 1, the ladder | conceptual |
| Table 2, Figure 3, the matrix | `run_ladder_l1l2.py`, `run_ladder_l3_band.py`, `run_ladder_axes.py`, `make_ladder_table.py`, `figures_ladder.py` |
| Figure 2, the monitor | `figures_schematic.py` |
| Table 3, who is treated | `run_real_axis4.py` |
| Table 4, Figure 5, decomposition | `run_real_axis4.py`, `figures_real.py` |
| Table 5, three definitions | `run_real_bundle.py` |
| Figure 4, feedback sweep | `run_feedback_sweep.py`, `figures_sweep.py` |
| Section 4.4, imaging arm | `run_ladder_imaging.py` and `70_performative.py` in `D:\image_data_mjb\nih_drift` |
| Section 4.6, the power check | `run_real_axis4.py` plus the injected-shift diagnostic |

The working note with the full set of results, including the things that did not work, is
`../analysis/LADDER_STAGE1.md`.

## Data

Sepsis: MIMIC-IV through the delivered extract in `../temporal_pre6/`, plus three tables pulled
from the source database and filtered to the 9{,}976 delivered admissions — hourly SOFA
(357{,}055 rows), antibiotic starts (13{,}018 rows) and crystalloid boluses (50{,}783 rows).

Imaging: NIH ChestX-ray14 splits and cached embeddings under `D:\image_data_mjb`.

## Before submitting

1. Cite the companion paper by its eventual DOI rather than as a manuscript.
2. The advisor's paper is cited as in submission; update when it is published.
3. Swap in `biometrics.cls` and re-check float placement.
4. The imaging magnitude difference (Section 4.4) needs one sentence from whoever holds the imaging
   code, to confirm the band interpretation.
5. The summary is 290 words; Biometrics suggests 250. Cut one clause if the editor objects.
