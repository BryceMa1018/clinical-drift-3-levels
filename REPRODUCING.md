# Reproducing What each drift monitor can and cannot see

Each row is a script, what it produces, and roughly how long it takes on a laptop.

| script | produces | time |
|---|---|---|
| `code/analysis/run_ladder_l1l2.py` | levels 1 and 2 over eight scenarios | 6 min |
| `code/analysis/run_ladder_l3_band.py` | level 3, the band martingale | 10 min |
| `code/analysis/run_ladder_samplesize.py` | power against cohort size | 12 min |
| `code/analysis/run_real_axis4.py` | the real treatment data | 4 min |
| `code/analysis/run_real_decomposition.py` | the treated/untreated decomposition | 3 min |
| `code/analysis/figures_vantage.py` | the schematic figure | 5 s |
| `code/analysis/figures_real.py` | the real-data figure | 5 s |

All scripts write to `code/analysis/out/`; the curated tables the manuscript
cites were copied into `results/tables/`.

Run `python verify_data.py` first: it reports which inputs are present.
