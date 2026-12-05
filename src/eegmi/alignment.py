"""Euclidean Alignment (He & Wu, 2019): make every person's EEG look statistically similar.

For each subject, compute the average spatial covariance R of their trials and whiten every
trial with R^(-1/2). After this, each subject's mean covariance is the identity matrix, which
removes much of the person-to-person difference before any classifier sees the data.

It needs only *unlabelled* trials from a person, so a new user can be aligned from a short
rest/warm-up recording without the labelled calibration session that BCIs normally require.
"""
from __future__ import annotations

import numpy as np


def _inv_sqrt(mat: np.ndarray) -> np.ndarray:
    vals, vecs = np.linalg.eigh(mat)
    vals = np.clip(vals, 1e-10, None)
    return (vecs * (1.0 / np.sqrt(vals))) @ vecs.T


def reference_matrix(X: np.ndarray) -> np.ndarray:
    """Mean spatial covariance of a set of trials (n_trials, n_channels, n_samples)."""
    covs = np.einsum("nct,ndt->ncd", X, X) / X.shape[-1]
    return covs.mean(axis=0)


def align(X: np.ndarray) -> np.ndarray:
    """Whiten one subject's trials by their own mean covariance."""
    return np.einsum("cd,ndt->nct", _inv_sqrt(reference_matrix(X)), X)


def align_per_subject(X: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Align each subject separately. Uses no labels, and never mixes data between subjects."""
    out = np.empty_like(X)
    for g in np.unique(groups):
        idx = groups == g
        out[idx] = align(X[idx])
    return out
