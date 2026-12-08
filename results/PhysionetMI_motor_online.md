# Online alignment - PhysionetMI_motor (20 people, leave-one-subject-out)

## CSP+LDA

| Condition | All trials | First 20 trials | After trial 40 |
|---|---|---|---|
| No alignment | 59.3% | 57.0% | 64.0% |
| Online alignment (from trial 1) | 65.7% | 63.7% | 69.0% |
| Warm-up: first 5 trials | 64.2% | 64.7% | 65.0% |
| Offline: all trials (upper bound) | 65.1% | 63.2% | 69.0% |

Accuracy by trial number (mean over people):

| Condition | trials 1-5 | trials 6-10 | trials 11-20 | trials 21-40 | trials 41-80 | trials 81+ |
|---|---|---|---|---|---|---|
| No alignment | 56.0% | 55.0% | 58.5% | 60.5% | 64.0% | - |
| Online alignment (from trial 1) | 60.0% | 64.0% | 65.5% | 66.8% | 69.0% | - |
| Warm-up: first 5 trials | - | 65.0% | 64.5% | 63.7% | 65.0% | - |
| Offline: all trials (upper bound) | 56.0% | 64.0% | 66.5% | 66.0% | 69.0% | - |

Paired Wilcoxon tests (per-person accuracy):

- online vs none, all trials: p = 0.0185
- online vs warm-up 5, after trial 40: p = 0.0633
- online vs offline, all trials: p = 0.899

## TS+LR

| Condition | All trials | First 20 trials | After trial 40 |
|---|---|---|---|
| No alignment | 57.9% | 56.8% | 55.0% |
| Online alignment (from trial 1) | 61.1% | 61.0% | 63.0% |
| Warm-up: first 5 trials | 61.0% | 61.0% | 64.0% |
| Offline: all trials (upper bound) | 59.8% | 59.0% | 62.0% |

Accuracy by trial number (mean over people):

| Condition | trials 1-5 | trials 6-10 | trials 11-20 | trials 21-40 | trials 41-80 | trials 81+ |
|---|---|---|---|---|---|---|
| No alignment | 57.0% | 56.0% | 57.0% | 59.7% | 55.0% | - |
| Online alignment (from trial 1) | 56.0% | 60.0% | 64.0% | 60.7% | 63.0% | - |
| Warm-up: first 5 trials | - | 59.0% | 62.0% | 60.2% | 64.0% | - |
| Offline: all trials (upper bound) | 54.0% | 58.0% | 62.0% | 60.0% | 62.0% | - |

Paired Wilcoxon tests (per-person accuracy):

- online vs none, all trials: p = 0.0636
- online vs warm-up 5, after trial 40: p = 0.959
- online vs offline, all trials: p = 0.211
