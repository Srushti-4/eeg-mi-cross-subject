# Results

Every file here is produced by a script in `scripts/` and can be regenerated.

| Files | What | Made by |
|---|---|---|
| `BNCI2014_001_per_subject.csv` | One row per method x alignment x held-out person (BCI IV 2a, 9 people) | `run_baselines.py` |
| `BNCI2014_001_comparison.md/.png` | Table and chart: mean, worst person, Wilcoxon p vs CSP+LDA | `compare.py` |
| `PhysionetMI_*` | PhysioNet, 20 people, all 64 electrodes (`_shrink0.5`: shrunk alignment) | `run_baselines.py`, `compare.py` |
| `PhysionetMI_motor_*` | PhysioNet, 20 people, 21 motor electrodes | `run_baselines.py --channels motor` |
| `PhysionetMI109_motor_*` | PhysioNet, all 109 people, 21 motor electrodes | `run_baselines.py --subjects 1-109` |
| `*_warmup.csv/.md` | Alignment from only the first N unlabelled trials | `warmup.py` |
| `cross_*_to_*.csv/.md` | Train on one dataset, test on the other | `cross_dataset.py` |
| `who_benefits.*` | Per-person gain from alignment vs signal properties | `who_benefits.py` |
| `alignment_picture.png` | Trials before/after alignment, 2-D map | `alignment_picture.py` |
| `figures/` | Exploratory plots (power spectra) | `explore.py` |

`*_summary.csv` files are the same results averaged per method. `cache/` (not in git) holds preprocessed
trials so reruns start in seconds.
