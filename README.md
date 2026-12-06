# Calibration-free motor-imagery EEG decoding

Brain-computer interfaces that read imagined hand movements usually need a **calibration session for
every new user**, because everyone's brain signals look different. This project asks: how well can a
decoder trained on *other people* work on a **brand-new person with no labelled calibration data**,
and which lightweight methods close that gap?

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
| 5 | Second dataset (PhysioNet MI, 20 subjects) | done - see results below |
| 6 | Write-up | this README and [docs/writeup.pdf](docs/writeup.pdf) |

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
| CSP+LDA + EA | 75.0% | 10.8 | 61.5% | +10.5 | 0.008 | 975 | 0.04 ms | 9 |
| TS+LR+mirror | 71.9% | 15.4 | 51.0% | +7.4 | 0.039 | 738 | 0.94 ms | 9 |
| TS+LR+mirror + EA | 71.8% | 15.3 | 51.4% | +7.3 | 0.039 | 738 | 0.87 ms | 9 |
| TS+LR + EA | 71.8% | 12.7 | 56.6% | +7.3 | 0.027 | 738 | 0.52 ms | 9 |
| CSP+LDA+mirror + EA | 71.6% | 14.6 | 56.2% | +7.1 | 0.055 | 975 | 0.07 ms | 9 |
| CSP+LDA+mirror | 71.5% | 14.9 | 54.9% | +6.9 | 0.039 | 975 | 0.08 ms | 9 |
| TS+LR | 70.6% | 12.8 | 53.8% | +6.1 | 0.039 | 738 | 0.51 ms | 9 |
| EEGNet | 69.5% | 16.6 | 50.7% | +5.0 | 0.297 | 1,714 | 0.39 ms | 9 |
| EEGNet + EA | 69.3% | 14.3 | 52.8% | +4.7 | 0.098 | 1,714 | 0.33 ms | 9 |
| CSP+LDA | 64.5% | 14.1 | 50.7% | +0.0 | - | 975 | 0.04 ms | 9 |

![Comparison](results/figures/BNCI2014_001_comparison.png)

**What this shows**

- **Alignment is the biggest single win**: CSP+LDA + EA is +10.5 points over CSP+LDA (p = 0.008) and
  lifts the worst person from chance (51%) to 62%, using only unlabelled trials from the new person.
- **Mirror augmentation helps when there is no alignment** (CSP+LDA 64.5% -> 71.5%, p = 0.039), but
  **adds nothing on top of alignment** (75.0% -> 71.6%). Both seem to fix the same problem: models
  over-fitting to how one person's signals happen to be laid out. Alignment does it better.
- So mirroring is useful when unlabelled data from the new user is **not** available at all (pure
  zero-shot), and alignment is better when a short warm-up recording is possible.
- **EEGNet does not beat the classic methods here** (69.3-69.5%, not significant vs CSP+LDA): with only
  8 training people, a small neural network has too little data. CSP+LDA + EA is also ~10x faster
  per trial and has fewer weights (975 vs 1,714), so it is the better choice for a cheap headset.
- Subjects 2 and 5 stay around 51-63% with every method - the open problem for future work.

## Results - PhysioNet MI (20 subjects, left vs right hand imagery)

Same protocol on a second, harder dataset: 64 channels but only ~45 trials per person, recorded with a
cheaper setup. 20 subjects (1-20; downloading all 109 was too slow for this run). EEGNet was not run here.

| Method | Mean accuracy | Std | Worst person | vs CSP+LDA (points) | p (Wilcoxon) | Weights | Time/trial | Subjects |
|---|---|---|---|---|---|---|---|---|
| TS+LR + EA | 60.8% | 7.6 | 44.4% | +2.8 | 0.383 | 6,177 | 7.63 ms | 20 |
| CSP+LDA+mirror | 60.7% | 13.5 | 42.2% | +2.7 | 0.191 | 8,199 | 0.21 ms | 20 |
| CSP+LDA+mirror + EA | 60.3% | 15.1 | 40.0% | +2.3 | 0.477 | 8,199 | 0.16 ms | 20 |
| TS+LR+mirror | 60.1% | 11.1 | 46.7% | +2.1 | 0.477 | 6,177 | 6.56 ms | 20 |
| TS+LR | 59.0% | 8.8 | 44.4% | +1.0 | 0.872 | 6,177 | 5.64 ms | 20 |
| TS+LR+mirror + EA | 58.7% | 9.2 | 44.4% | +0.7 | 0.777 | 6,177 | 6.85 ms | 20 |
| CSP+LDA + EA | 58.2% | 10.2 | 40.0% | +0.2 | 1.000 | 8,199 | 0.15 ms | 20 |
| CSP+LDA | 58.0% | 11.0 | 31.1% | +0.0 | - | 8,199 | 0.11 ms | 20 |

![PhysioNet comparison](results/PhysionetMI_comparison.png)

**What this shows**

- Everything is much harder here (58-61%, vs 64-75% on BCI IV 2a), and **no method is significantly
  better than CSP+LDA** (all p > 0.19). With ~45 short trials per person, each held-out score is noisy.
- **Mirror augmentation still helps CSP+LDA** (+2.7 points) and lifts the worst person from 31% to 42% -
  the same direction as on BCI IV 2a, but not significant.
- **Euclidean alignment does not transfer** with all 64 channels: it barely changes CSP+LDA (+0.2). The fix
  is below.
- Honest summary: the BCI IV 2a gains are real there but **shrink on a second dataset**; a bigger sample
  (all 109 PhysioNet subjects) is needed before claiming either method generalises.

### Why alignment failed on PhysioNet - and the fix

Two possible causes: (a) the 64x64 reference covariance is estimated badly from few trials, or (b) whitening
all 64 channels boosts the many non-motor electrodes (frontal, occipital) as much as the motor ones, so
their noise drowns the signal. I tested both:

- **(a) Shrinkage** (`--shrink 0.5`, reference pulled halfway towards identity): CSP+LDA + EA goes from
  58.2% to only 59.2%, and TS+LR + EA drops from 60.8% to 59.4%. Not the main problem - with ~45 trials x 256 samples the covariance is estimated well.
- **(b) Only the 21 motor-cortex electrodes** (`--channels motor`, the same area BCI IV 2a covers):

| Method | Mean accuracy | Std | Worst person | vs CSP+LDA (points) | p (Wilcoxon) | Weights | Time/trial | Subjects |
|---|---|---|---|---|---|---|---|---|
| TS+LR+mirror + EA | 63.4% | 15.2 | 46.7% | +4.1 | 0.147 | 673 | 0.68 ms | 20 |
| CSP+LDA + EA | 63.2% | 15.1 | 40.0% | +3.9 | 0.079 | 889 | 0.06 ms | 20 |
| CSP+LDA+mirror + EA | 63.0% | 15.2 | 42.2% | +3.7 | 0.139 | 889 | 0.06 ms | 20 |
| TS+LR+mirror | 62.3% | 13.0 | 37.8% | +3.0 | 0.155 | 673 | 0.71 ms | 20 |
| CSP+LDA+mirror | 61.9% | 13.9 | 40.0% | +2.6 | 0.170 | 889 | 0.06 ms | 20 |
| CSP+LDA | 59.3% | 15.2 | 33.3% | +0.0 | - | 889 | 0.06 ms | 20 |
| TS+LR | 57.9% | 11.8 | 37.8% | -1.4 | 0.856 | 673 | 0.65 ms | 20 |
| TS+LR + EA | 57.1% | 10.5 | 42.2% | -2.2 | 0.672 | 673 | 0.72 ms | 20 |

![PhysioNet motor channels](results/PhysionetMI_motor_comparison.png)

With motor channels only, **alignment works again** (CSP+LDA 59.3% -> 63.2%, p = 0.079) and alignment plus
mirroring is the best combination (63.4%). Every method is also ~2-10x faster per trial and ~9x smaller. So
cause (b): on a dense cap, pick the motor electrodes before aligning. With 20 people the gains are still
not significant at p < 0.05 - the 109-subject run is the test.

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

- 9 subjects in BCI IV 2a is small; p-values are indicative. PhysioNet used 20 of 109 subjects and no EEGNet.
- One preprocessing setup (8-30 Hz, 0.5-2.5 s) for all methods; EEGNet is trained with fixed settings
  and no tuning, on CPU.
- Mirror augmentation assumes a left/right-symmetric montage and a left-vs-right-hand task.

## References

- He & Wu (2019), *Transfer learning for brain-computer interfaces: a Euclidean space data alignment approach*, IEEE TBME.
- Barachant et al. (2012), *Multiclass brain-computer interface classification by Riemannian geometry*, IEEE TBME.
- Jayaram & Barachant (2018), *MOABB: trustworthy algorithm benchmarking for BCIs*, J. Neural Eng.
- Lawhern et al. (2018), *EEGNet: a compact convolutional neural network for EEG-based BCIs*, J. Neural Eng.
- Schalk et al. (2004), *BCI2000: a general-purpose brain-computer interface system* (PhysioNet EEG Motor Movement/Imagery data).
