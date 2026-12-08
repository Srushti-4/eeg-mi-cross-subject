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
    # Relative floor: EEG in volts has covariance eigenvalues ~1e-12, so an absolute floor would
    # clip every one of them and silently undo the whitening.
    vals = np.clip(vals, vals.max() * 1e-12, None)
    return (vecs * (1.0 / np.sqrt(vals))) @ vecs.T


def reference_matrix(X: np.ndarray) -> np.ndarray:
    """Mean spatial covariance of a set of trials (n_trials, n_channels, n_samples)."""
    covs = np.einsum("nct,ndt->ncd", X, X) / X.shape[-1]
    return covs.mean(axis=0)


def shrink_reference(R: np.ndarray, shrink: float) -> np.ndarray:
    """Pull R towards a scaled identity. With many channels, plain whitening boosts weak,
    noise-dominated directions as much as the strong motor rhythms; shrinkage limits that."""
    if not shrink:
        return R
    return (1.0 - shrink) * R + shrink * (np.trace(R) / R.shape[0]) * np.eye(R.shape[0])


def align(X: np.ndarray, shrink: float = 0.0) -> np.ndarray:
    """Whiten one subject's trials by their own (optionally shrunk) mean covariance."""
    return np.einsum("cd,ndt->nct", _inv_sqrt(shrink_reference(reference_matrix(X), shrink)), X)


def align_per_subject(X: np.ndarray, groups: np.ndarray, shrink: float = 0.0) -> np.ndarray:
    """Align each subject separately. Uses no labels, and never mixes data between subjects."""
    out = np.empty_like(X)
    for g in np.unique(groups):
        idx = groups == g
        out[idx] = align(X[idx], shrink)
    return out


def align_online(X: np.ndarray, shrink: float = 0.0) -> np.ndarray:
    """Causal (online) alignment for a new user, with no warm-up.

    Trial k is whitened with the mean covariance of trials 0..k only - the trials the system has
    already seen when it has to decode trial k. Uses no labels and never looks ahead, so it matches
    real-time use from the very first trial. Trials must be in recording order.
    """
    covs = np.einsum("nct,ndt->ncd", X, X) / X.shape[-1]
    running = np.cumsum(covs, axis=0) / np.arange(1, len(X) + 1)[:, None, None]
    out = np.empty_like(X)
    for k in range(len(X)):
        out[k] = _inv_sqrt(shrink_reference(running[k], shrink)) @ X[k]
    return out
