"""Leave-one-subject-out (LOSO) evaluation: train on everyone else, test on a brand-new person.

This is the honest test for "works without calibration". The held-out subject's labels are
never used for training. When alignment is on, each subject is aligned with their own
*unlabelled* trials only (see alignment.py), so no information leaks between people.

Results can be written row by row to a CSV (`checkpoint`), and folds already in that file are
skipped - so a long run that gets interrupted resumes where it stopped.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score

from .alignment import align_per_subject
from .pipelines import PIPELINES, model_size

KEY = ["pipeline", "aligned", "subject"]


def loso_splits(groups: np.ndarray, test_subjects=None):
    """Yield (subject, train_idx, test_idx) with the test subject completely held out."""
    for s in np.unique(groups):
        if test_subjects is not None and s not in test_subjects:
            continue
        test = np.flatnonzero(groups == s)
        train = np.flatnonzero(groups != s)
        assert not set(groups[train]) & {s}, "leakage: test subject found in training data"
        yield s, train, test


def _done(checkpoint) -> set:
    if checkpoint is None or not Path(checkpoint).exists():
        return set()
    prev = pd.read_csv(checkpoint)
    return {(p, bool(a), int(s)) for p, a, s in prev[KEY].itertuples(index=False)}


def evaluate(X: np.ndarray, y: np.ndarray, groups: np.ndarray, pipelines: list[str] | None = None,
             alignment: tuple[bool, ...] = (False, True), ch_names: list[str] | None = None,
             test_subjects=None, checkpoint=None, verbose: bool = True,
             shrink: float = 0.0) -> pd.DataFrame:
    """One row per (pipeline, alignment, held-out subject) with accuracy, kappa and timing."""
    names = pipelines or ["CSP+LDA", "TS+LR"]
    unknown = set(names) - set(PIPELINES)
    if unknown:
        raise ValueError(f"Unknown pipeline(s): {', '.join(sorted(unknown))}. Choose from: {', '.join(PIPELINES)}")
    done = _done(checkpoint)
    rows = []
    for aligned in alignment:
        Xa = align_per_subject(X, groups, shrink) if aligned else X
        for name in names:
            for subject, train, test in loso_splits(groups, test_subjects):
                if (name, aligned, int(subject)) in done:
                    continue
                model = PIPELINES[name](ch_names)
                t0 = time.perf_counter()
                model.fit(Xa[train], y[train])
                fit_s = time.perf_counter() - t0
                t0 = time.perf_counter()
                pred = model.predict(Xa[test])
                ms_per_trial = (time.perf_counter() - t0) / len(test) * 1000
                row = {"pipeline": name, "aligned": aligned, "subject": int(subject),
                       "accuracy": accuracy_score(y[test], pred), "kappa": cohen_kappa_score(y[test], pred),
                       "n_test": len(test), "fit_s": round(fit_s, 2), "ms_per_trial": ms_per_trial,
                       "n_params": model_size(model)}
                rows.append(row)
                if checkpoint is not None:
                    pd.DataFrame([row]).to_csv(checkpoint, mode="a", index=False,
                                               header=not Path(checkpoint).exists())
                if verbose:
                    print(f"  {name:15s} aligned={aligned!s:5s} subject {subject:>3}: "
                          f"accuracy {row['accuracy']:.3f}  ({fit_s:.0f}s)", flush=True)
    return pd.DataFrame(rows)


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    """Mean and spread across held-out subjects - report both, never only the mean."""
    g = results.groupby(["pipeline", "aligned"])
    out = g.agg(mean_accuracy=("accuracy", "mean"), std_accuracy=("accuracy", "std"),
                worst_subject=("accuracy", "min"), best_subject=("accuracy", "max"),
                mean_kappa=("kappa", "mean"), ms_per_trial=("ms_per_trial", "mean"),
                n_params=("n_params", "median"), subjects=("subject", "nunique"))
    return out.round(3).reset_index().sort_values("mean_accuracy", ascending=False)
