# Online alignment - BNCI2014_001 (9 people, leave-one-subject-out)

## CSP+LDA

| Condition | All trials | First 20 trials | After trial 40 |
|---|---|---|---|
| No alignment | 64.5% | 68.9% | 63.9% |
| Online alignment (from trial 1) | 74.8% | 77.2% | 74.7% |
| Warm-up: first 5 trials | 71.2% | 79.3% | 70.7% |
| Offline: all trials (upper bound) | 75.0% | 76.1% | 75.4% |

Accuracy by trial number (mean over people):

| Condition | trials 1-5 | trials 6-10 | trials 11-20 | trials 21-40 | trials 41-80 | trials 81+ |
|---|---|---|---|---|---|---|
| No alignment | 68.9% | 71.1% | 67.8% | 67.8% | 65.8% | 63.5% |
| Online alignment (from trial 1) | 73.3% | 82.2% | 76.7% | 73.3% | 77.8% | 74.1% |
| Warm-up: first 5 trials | - | 77.8% | 80.0% | 72.2% | 75.0% | 69.8% |
| Offline: all trials (upper bound) | 82.2% | 75.6% | 73.3% | 68.9% | 79.2% | 74.6% |

Paired Wilcoxon tests (per-person accuracy):

- online vs none, all trials: p = 0.00781
- online vs warm-up 5, after trial 40: p = 0.0547
- online vs offline, all trials: p = 0.789

## TS+LR

| Condition | All trials | First 20 trials | After trial 40 |
|---|---|---|---|
| No alignment | 70.6% | 78.3% | 70.0% |
| Online alignment (from trial 1) | 71.2% | 73.3% | 70.9% |
| Warm-up: first 5 trials | 69.4% | 74.8% | 69.0% |
| Offline: all trials (upper bound) | 71.8% | 76.1% | 71.3% |

Accuracy by trial number (mean over people):

| Condition | trials 1-5 | trials 6-10 | trials 11-20 | trials 21-40 | trials 41-80 | trials 81+ |
|---|---|---|---|---|---|---|
| No alignment | 71.1% | 73.3% | 84.4% | 70.0% | 73.1% | 69.4% |
| Online alignment (from trial 1) | 68.9% | 77.8% | 73.3% | 72.8% | 71.7% | 70.8% |
| Warm-up: first 5 trials | - | 75.6% | 74.4% | 70.0% | 72.5% | 68.4% |
| Offline: all trials (upper bound) | 73.3% | 75.6% | 77.8% | 72.8% | 73.1% | 71.0% |

Paired Wilcoxon tests (per-person accuracy):

- online vs none, all trials: p = 0.68
- online vs warm-up 5, after trial 40: p = 0.109
- online vs offline, all trials: p = 0.383
