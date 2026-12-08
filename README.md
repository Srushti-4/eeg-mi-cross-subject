# Calibration-free motor-imagery EEG decoding

[![tests](https://github.com/Srushti-4/eeg-mi-cross-subject/actions/workflows/tests.yml/badge.svg)](https://github.com/Srushti-4/eeg-mi-cross-subject/actions/workflows/tests.yml)

Brain-computer interfaces that read imagined hand movements usually need a **calibration session for
every new user**, because everyone's brain signals look different. This project asks: how well can a
decoder trained on *other people* work on a **brand-new person with no labelled calibration data**,
and which lightweight methods close that gap?

**Headline: Euclidean alignment from unlabelled EEG lifts calibration-free accuracy on all 109 PhysioNet people
(61.7% -> 68.9%, p = 5e-12) and on BCI IV 2a (64.5% -> 75.0%).**

**Read the 2-page write-up: [docs/writeup.pdf](docs/writeup.pdf)** · Interactive results: https://srushtimohire.com/projects/eeg-bci/

Everything is evaluated **leave-one-subject-out (LOSO)**: train on all subjects except one, test on
the held-out subject, repeat for every subject, and report the mean *and* the spread.

## Status

| Step | What | Status |
|---|---|---|
| 1 | Load and look at public EEG (`scripts/explore.py`) | done |
| 2 | Public datasets via MOABB (BCI IV 2a, PhysioNet MI) | done |
| 3 | Baselines: CSP+LDA, Riemannian tangent space + LR, EEGNet; LOSO evaluation | done |
| 4 | Euclidean alignment (unsupervised, per subject) | done |
| 4 | **New idea: hemisphere-mirror augmentation** (`src/eegmi/mirror.py`) | done |
| 5 | Paired statistics (Wilcoxon), size and speed (`scripts/compare.py`) | done |
| 5 | Second dataset (PhysioNet MI: 20 subjects in detail, all 109 for the main result) | done - see results below |
| 6 | Write-up | this README and [docs/writeup.pdf](docs/writeup.pdf) |
| 7 | **Online alignment: no warm-up at all** (`scripts/online.py`) | done - see below |

## What alignment does, in one picture

![Before and after alignment](results/alignment_picture.png)

Every dot is one trial of brain signals, placed by its spatial pattern. **Before alignment, each person
forms their own cluster**, so a decoder trained on other people meets a newcomer somewhere it has never
seen. **After alignment, everyone is centred on the same point**, so the decoder's boundary fits a new
person too. Alignment needs only unlabelled EEG from the new person (`scripts/alignment_picture.py`).

## The new idea: hemisphere-mirror augmentation

Imagining the **left** hand changes the rhythm over the **right** motor cortex, and vice versa. So a
left-hand trial with its left/right electrodes swapped (C3<->C4, FC1<->FC2, ...) looks like a
plausible right-hand trial. Training on the original trials **plus** their mirrored, relabelled copies
doubles the data and pushes the model to learn the left/right symmetry instead of one person's quirks.
It needs no extra data, no labels from the new user, and adds no cost at prediction time. Mirroring
commutes with Euclidean alignment (tested in `tests/test_core.py`), so the two can be combined.

## Results - BCI Competition IV 2a (9 subjects, left vs right hand)

Leave-one-subject-out, no labelled data from the test person. Chance = 50%. "EA" = Euclidean alignment.
p = Wilcoxon signed-rank test against classic CSP+LDA, paired by subject (9 subjects, so treat p-values
as indicative).

| Method | Mean accuracy | Std | Worst person | vs CSP+LDA (points) | p (Wilcoxon) | Weights | Time/trial | Subjects |
|---|---|---|---|---|---|---|---|---|
| CSP+LDA + EA | 75.0% | 10.8 | 61.5% | +10.5 | 0.008 | 975 | 0.07 ms | 9 |
| CSP+LDA+mirror + EA | 74.6% | 12.9 | 60.4% | +10.1 | 0.020 | 975 | 0.09 ms | 9 |
| EEGNet + EA | 73.2% | 12.2 | 58.7% | +8.7 | 0.020 | 1,714 | 0.35 ms | 9 |
| TS+LR+mirror + EA | 72.8% | 13.7 | 53.1% | +8.3 | 0.039 | 738 | 1.58 ms | 9 |
| TS+LR+mirror | 71.9% | 15.4 | 51.0% | +7.4 | 0.039 | 738 | 0.94 ms | 9 |
| TS+LR + EA | 71.8% | 12.7 | 56.6% | +7.3 | 0.027 | 738 | 1.39 ms | 9 |
| CSP+LDA+mirror | 71.5% | 14.9 | 54.9% | +6.9 | 0.039 | 975 | 0.08 ms | 9 |
| TS+LR | 70.6% | 12.8 | 53.8% | +6.1 | 0.039 | 738 | 0.51 ms | 9 |
| EEGNet | 69.5% | 16.6 | 50.7% | +5.0 | 0.297 | 1,714 | 0.39 ms | 9 |
| CSP+LDA | 64.5% | 14.1 | 50.7% | +0.0 | - | 975 | 0.04 ms | 9 |

![Comparison](results/BNCI2014_001_comparison.png)

**What this shows**

- **Alignment is the biggest single win**: CSP+LDA + EA is +10.5 points over CSP+LDA (p = 0.008) and
  lifts the worst person from chance (51%) to 62%, using only unlabelled trials from the new person.
- **Mirror augmentation alone** lifts CSP+LDA from 64.5% to 71.5% (p = 0.039) with *no* data at all from the
  new person - the option for pure zero-shot use.
- **Mirror + alignment** is about as good as alignment alone here (74.6% vs 75.0% for CSP+LDA; 72.8% vs 71.8%
  for TS+LR): with 288 trials per person, alignment already removes most of the person-specific bias.
- **EEGNet** benefits from alignment too (69.5% -> 73.2%, p = 0.020) but does not beat CSP+LDA + EA with only
  8 training people; CSP+LDA + EA is also ~5x faster per trial with fewer weights (975 vs 1,714).
- Subjects 2 and 5 stay around 55-63% with every method - the open problem for future work.

## How long a warm-up does a new user need?

Alignment needs unlabelled trials from the new person. Here the held-out person is aligned using only their
**first N trials** and scored on the trials after the first 40 (`scripts/warmup.py`):

| Method + EA | 5 trials | 10 trials | 20 trials | 40 trials | all trials |
|---|---|---|---|---|---|
| CSP+LDA | 70.7% | 70.3% | 71.6% | 72.0% | 75.4% |
| TS+LR | 69.0% | 68.5% | 69.2% | 68.5% | 71.3% |

Without alignment CSP+LDA scores 64.5%. **Just 5 unlabelled trials (about 30 seconds) recover most of the
gain** (70.7%); a longer recording adds the rest.

PhysioNet (21 motor electrodes, scored after the first 20 trials):

| Method + EA | 5 trials | 10 trials | 20 trials | all trials |
|---|---|---|---|---|
| CSP+LDA | 64.0% | 64.2% | 66.4% | 66.6% |
| TS+LR | 61.0% | 60.6% | 59.0% | 60.4% |

CSP+LDA without alignment scores 59.3% there; 5 trials give 64.0% and 20 trials 66.4%.

## No warm-up at all: online alignment

A real-time BCI doesn't have to wait for a warm-up: it can update the alignment as trials arrive.
`align_online` whitens trial *k* with the mean covariance of trials 1..*k* only - no labels and no look-ahead,
so it can decode from the **very first trial** (`scripts/online.py`). Same models, same trials:

| CSP+LDA, BCI IV 2a (9 people) | All trials | First 20 trials | After trial 40 |
|---|---|---|---|
| No alignment | 64.5% | 68.9% | 63.9% |
| **Online alignment (from trial 1)** | **74.8%** | 77.2% | 74.7% |
| Warm-up: first 5 trials (scored from trial 6) | 71.2% | 79.3% | 70.7% |
| Offline: all trials, incl. future ones (upper bound) | 75.0% | 76.1% | 75.4% |

| CSP+LDA, PhysioNet (20 people, 21 motor electrodes) | All trials | First 20 trials |
|---|---|---|
| No alignment | 59.3% | 57.0% |
| **Online alignment (from trial 1)** | **65.7%** | 63.7% |
| Warm-up: first 5 trials | 64.2% | 64.7% |
| Offline: all trials (upper bound) | 65.1% | 63.2% |

- **Online alignment matches the offline upper bound** (74.8% vs 75.0%, p = 0.79; 65.7% vs 65.1%, p = 0.90)
  while using only past trials, and clearly beats no alignment (p = 0.008 on BCI IV 2a, p = 0.019 on
  PhysioNet).
- It is at least as good as a 5-trial warm-up later in the session (74.7% vs 70.7% after trial 40,
  p = 0.055) - because it keeps improving its estimate instead of freezing it after 5 trials.
- With TS+LR the gain is small (71.2% vs 70.6% on BCI IV 2a), as with offline alignment for that model.
- Early-trial numbers are noisy: "trials 1-5" is only 45 trials on BCI IV 2a. Full tables, including
  accuracy by trial number: [BCI IV 2a](results/BNCI2014_001_online.md), [PhysioNet](results/PhysionetMI_motor_online.md).

## Results - PhysioNet MI (20 subjects, 21 motor electrodes)

A second, harder dataset: different lab and amplifier, only ~45 trials per person. I use the 21 electrodes
over the motor cortex (`--channels motor`, the same area BCI IV 2a covers).

| Method | Mean accuracy | Std | Worst person | vs CSP+LDA (points) | p (Wilcoxon) | Weights | Time/trial | Subjects |
|---|---|---|---|---|---|---|---|---|
| CSP+LDA+mirror + EA | 66.1% | 13.8 | 46.7% | +6.8 | 0.002 | 889 | 0.14 ms | 20 |
| CSP+LDA + EA | 65.1% | 12.8 | 46.7% | +5.8 | 0.006 | 889 | 0.13 ms | 20 |
| TS+LR+mirror + EA | 63.2% | 15.0 | 42.2% | +3.9 | 0.155 | 673 | 1.79 ms | 20 |
| TS+LR+mirror | 62.3% | 13.0 | 37.8% | +3.0 | 0.155 | 673 | 0.71 ms | 20 |
| CSP+LDA+mirror | 61.9% | 13.9 | 40.0% | +2.6 | 0.170 | 889 | 0.06 ms | 20 |
| EEGNet + EA | 60.8% | 10.5 | 42.2% | +1.4 | 0.513 | 1,698 | 0.47 ms | 20 |
| TS+LR + EA | 59.8% | 12.5 | 37.8% | +0.4 | 0.827 | 673 | 2.29 ms | 20 |
| CSP+LDA | 59.3% | 15.2 | 33.3% | +0.0 | - | 889 | 0.06 ms | 20 |
| TS+LR | 57.9% | 11.8 | 37.8% | -1.4 | 0.856 | 673 | 0.65 ms | 20 |
| EEGNet | 57.1% | 8.8 | 40.0% | -2.2 | 0.868 | 1,698 | 0.34 ms | 20 |

![PhysioNet comparison](results/PhysionetMI_motor_comparison.png)

**What this shows**

- **The result replicates**: alignment lifts CSP+LDA from 59.3% to 65.1% (p = 0.006).
- **Mirror + alignment is the best method here** (66.1%, p = 0.002). With only ~45 trials per person,
  doubling the training data with mirrored copies adds on top of alignment.
- TS+LR gains little from alignment on this dataset (57.9% -> 59.8%). EEGNet gains from it (57.1% -> 60.8%)
  but stays well behind CSP+LDA + EA - again, too little data per person for a neural network.

### All 109 PhysioNet subjects (21 motor electrodes)

The full dataset, so the statistics are no longer limited by sample size:

| Method | Mean accuracy | Std | Worst person | vs CSP+LDA (points) | p (Wilcoxon) | Weights | Time/trial | Subjects |
|---|---|---|---|---|---|---|---|---|
| CSP+LDA+mirror + EA | 69.0% | 14.5 | 42.2% | +7.3 | <0.001 | 889 | 0.09 ms | 109 |
| CSP+LDA + EA | 68.9% | 14.4 | 40.0% | +7.2 | <0.001 | 889 | 0.05 ms | 109 |
| CSP+LDA+mirror | 62.4% | 12.7 | 35.6% | +0.7 | 0.167 | 889 | 0.07 ms | 109 |
| CSP+LDA | 61.7% | 13.2 | 37.8% | +0.0 | - | 889 | 0.09 ms | 109 |

![PhysioNet, 109 subjects](results/PhysionetMI109_motor_comparison.png)

### Who does alignment help - and who does it fail?

Per-person analysis of the 109-person run (`scripts/who_benefits.py`):

- People: 109; improved 82, unchanged 11, worse 16; mean gain +7.2 points.
- Gain vs distance from the group's average signals: Spearman rho = +0.10, p = 0.28
- Gain vs accuracy without alignment: Spearman rho = -0.16, p = 0.097
- Gain vs mu-rhythm left/right difference: Spearman rho = +0.12, p = 0.21
- closest third: mean gain +6.2 points, 26/37 improve
- middle third: mean gain +8.2 points, 29/36 improve
- farthest third: mean gain +7.2 points, 27/36 improve
- People made worse: mean accuracy without alignment 63.5% vs 61.4% for the rest; mean loss -6.1.
- For scale: with ~45 test trials, one person's accuracy has a standard error of about 7 points, so losses of this size are within noise.

![Who benefits](results/who_benefits.png)

The benefit is **broad, not limited to unusual people**: it does not depend on how different a person's
signals are from the group, on their starting accuracy, or on the strength of their mu rhythm. The 16 people
made worse lose about 6 points on average - within the noise of a 45-trial test. A real gain for those
people needs more test trials per person, not a different method.

- **Alignment holds at scale: 61.7% -> 68.9% (+7.2 points, p = 5e-12); 82 of 109 people improve.**
- Mirroring adds little at this scale: alone +0.7 (p = 0.17), and on top of alignment 69.0% vs 68.9%
  (p = 0.89; 34 people better, 38 worse). With 108 training people there is already enough variety. So
  mirroring is useful when training data is scarce (9 people, or few trials per person), not at scale.

### All 64 electrodes vs the 21 motor electrodes

Same 20 people, every electrode on the cap:

| Method | Mean accuracy | Std | Worst person | vs CSP+LDA (points) | p (Wilcoxon) | Weights | Time/trial | Subjects |
|---|---|---|---|---|---|---|---|---|
| CSP+LDA + EA | 67.3% | 13.4 | 42.2% | +9.3 | 0.001 | 8,199 | 0.22 ms | 20 |
| CSP+LDA+mirror + EA | 64.2% | 16.1 | 33.3% | +6.2 | 0.048 | 8,199 | 0.27 ms | 20 |
| TS+LR + EA | 61.6% | 11.3 | 37.8% | +3.6 | 0.285 | 6,177 | 8.91 ms | 20 |
| CSP+LDA+mirror | 60.7% | 13.5 | 42.2% | +2.7 | 0.191 | 8,199 | 0.21 ms | 20 |
| TS+LR+mirror + EA | 60.7% | 13.3 | 42.2% | +2.7 | 0.327 | 6,177 | 5.54 ms | 20 |
| TS+LR+mirror | 60.1% | 11.1 | 46.7% | +2.1 | 0.477 | 6,177 | 6.56 ms | 20 |
| TS+LR | 59.0% | 8.8 | 44.4% | +1.0 | 0.872 | 6,177 | 5.64 ms | 20 |
| CSP+LDA | 58.0% | 11.0 | 31.1% | +0.0 | - | 8,199 | 0.11 ms | 20 |

![PhysioNet, 64 channels](results/PhysionetMI_comparison.png)

- **With all 64 electrodes, alignment gives the best PhysioNet result**: CSP+LDA + EA 67.3% (+9.3, p = 0.001),
  vs 65.1% with the 21 motor electrodes. Restricting to motor electrodes is a size/speed trade-off
  (889 vs 8,199 weights, ~2 points lower), not needed for accuracy.
- Mirroring helps on top of alignment with the 21 motor electrodes (66.1%) but not with all 64 (64.2%):
  the left/right pairs of distant electrodes (frontal, temporal, occipital) are less symmetric in function.
- Shrinking the alignment reference towards identity (`--shrink 0.5`) does not help: CSP+LDA + EA drops to 59.9%, TS+LR + EA is unchanged (61.6% -> 61.7%).

## Cross-dataset: train in one lab, test in another

The hardest calibration-free test (`scripts/cross_dataset.py`): train on all 20 PhysioNet people, test on
each of the 9 BCI IV 2a people - different lab, amplifier, cap and population - using the 22 electrodes
both datasets share.

| Trained on PhysionetMI -> tested on BNCI2014_001 | Mean | Std | Worst person |
|---|---|---|---|
| CSP+LDA+mirror + EA | 61.4% | 9.5 | 52.1% |
| CSP+LDA + EA | 61.3% | 9.4 | 51.4% |
| TS+LR + EA | 52.7% | 5.4 | 45.5% |
| CSP+LDA | 52.4% | 3.1 | 50.0% |
| TS+LR | 51.5% | 4.4 | 46.5% |
| CSP+LDA+mirror | 50.0% | 0.1 | 50.0% |

And the other way round (train on the 9 BCI IV 2a people, test on 20 PhysioNet people):

| Trained on BNCI2014_001 -> tested on PhysionetMI | Mean | Std | Worst person |
|---|---|---|---|
| CSP+LDA+mirror + EA | 55.4% | 12.3 | 40.0% |
| CSP+LDA + EA | 54.4% | 11.2 | 35.6% |
| TS+LR + EA | 53.7% | 8.2 | 40.0% |
| TS+LR | 49.8% | 3.2 | 42.2% |
| CSP+LDA+mirror | 49.3% | 2.0 | 46.7% |
| CSP+LDA | 48.2% | 5.7 | 33.3% |

Without alignment, a model trained in one lab is **at chance** in the other (48-52%). With alignment it
reaches **61%** (PhysioNet -> BCI IV 2a) and **55%** (the other way, from only 9 training people) -
alignment is what makes transfer between recording setups possible at all, and mirroring adds a little.

## A bug I found and fixed

While adding the warm-up experiment, a sanity check gave different numbers from the stored benchmark.
The cause: `_inv_sqrt` floored covariance eigenvalues at an absolute `1e-10`, but EEG in volts has
eigenvalues around `1e-11`-`1e-12`, so every eigenvalue was clipped and alignment was silently switched off
in some runs (the unit tests used unit-scale synthetic data and missed it). The floor is now relative, a
new test checks alignment at real EEG scale, and every aligned result was re-run. The original BCI IV 2a
CSP+LDA + EA and TS+LR + EA numbers reproduce exactly; the mirror + EA, EEGNet + EA and all PhysioNet
alignment numbers changed and are corrected above.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu   # only for EEGNet

pytest                                                      # offline tests on synthetic EEG
python scripts/run_baselines.py --synthetic                 # whole pipeline in seconds, no download
python scripts/explore.py --dataset BNCI2014_001 --subject 1
python scripts/run_baselines.py --dataset BNCI2014_001 --subjects 1-9 \
       --pipelines "CSP+LDA,TS+LR,CSP+LDA+mirror,TS+LR+mirror,EEGNet"
python scripts/compare.py results/BNCI2014_001_per_subject.csv

python scripts/download_physionet.py 1 109 --workers 6      # PhysioNet, parallel download
python scripts/run_baselines.py --dataset PhysionetMI --subjects 1-20 --channels motor        --pipelines "CSP+LDA,TS+LR,CSP+LDA+mirror,TS+LR+mirror"
python scripts/run_baselines.py --dataset PhysionetMI --subjects 1-20 --shrink 0.5 --alignment on
python scripts/warmup.py --dataset BNCI2014_001 --subjects 1-9 --n 5,10,20,40,all
python scripts/cross_dataset.py --train PhysionetMI:1-20 --test BNCI2014_001:1-9
python scripts/export_web.py web.json                       # data for the portfolio demo
python scripts/who_benefits.py results/PhysionetMI109_motor_per_subject.csv
python scripts/alignment_picture.py
```

The first real-data run downloads the dataset into `~/mne_data` (BCI IV 2a is a few hundred MB) and
caches the preprocessed trials in `results/cache/`. Results are saved one fold at a time and finished
folds are skipped, so an interrupted run resumes where it stopped.

## Layout

- `src/eegmi/data.py` - MOABB loader (left vs right hand, 8-30 Hz, 0.5-2.5 s, 128 Hz, with cache) and a
  synthetic EEG generator with person-to-person differences, for tests
- `src/eegmi/alignment.py` - Euclidean alignment: whiten each subject by their own mean covariance
  (optional shrinkage)
- `src/eegmi/mirror.py` - hemisphere-mirror augmentation
- `src/eegmi/eegnet.py` - EEGNet-8,2 in PyTorch with a scikit-learn interface
- `src/eegmi/pipelines.py` - CSP+LDA, tangent space + LR, EEGNet, and their mirrored versions
- `src/eegmi/evaluate.py` - resumable LOSO evaluation: accuracy, kappa, speed, model size
- `scripts/compare.py` - paired Wilcoxon tests, comparison table and chart
- `tests/` - leakage, alignment, mirroring and resume checks

## Why the evaluation is fair

- The held-out subject's **labels are never used** for training (a check runs on every fold).
- Alignment uses each subject's **own unlabelled** trials only. In practice that means a short
  warm-up recording from the new user - no labelled calibration. This is stated as an assumption,
  because it is not "zero data".
- Mirror augmentation is applied to **training** data only.
- Results report the **worst subject** as well as the mean: a BCI that fails for some people is not
  calibration-free.

## Limitations

- 9 subjects in BCI IV 2a is small, so its p-values are indicative; the main PhysioNet result uses all 109.
- One preprocessing setup (8-30 Hz, 0.5-2.5 s) for all methods; EEGNet is trained with fixed settings
  and no tuning, on CPU.
- Mirror augmentation assumes a left/right-symmetric montage and a left-vs-right-hand task.
- Online alignment is simulated on recorded sessions in recording order; a live system would also have to
  handle breaks, electrode drift and rest periods between trials.

## References

- He & Wu (2019), *Transfer learning for brain-computer interfaces: a Euclidean space data alignment approach*, IEEE TBME.
- Barachant et al. (2012), *Multiclass brain-computer interface classification by Riemannian geometry*, IEEE TBME.
- Jayaram & Barachant (2018), *MOABB: trustworthy algorithm benchmarking for BCIs*, J. Neural Eng.
- Lawhern et al. (2018), *EEGNet: a compact convolutional neural network for EEG-based BCIs*, J. Neural Eng.
- Schalk et al. (2004), *BCI2000: a general-purpose brain-computer interface system* (PhysioNet EEG Motor Movement/Imagery data).
