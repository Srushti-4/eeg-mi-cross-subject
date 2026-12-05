"""Hemisphere-mirror augmentation: the new idea tested in this project.

Imagining the LEFT hand changes the rhythm over the RIGHT motor cortex, and vice versa. So a
left-hand trial with its left/right electrodes swapped (C3<->C4, FC1<->FC2, ...) looks like a
plausible right-hand trial. Adding these mirrored copies, with swapped labels, doubles the
training data and teaches the model the left/right symmetry instead of one person's quirks.

Mirroring commutes with Euclidean alignment for a symmetric montage - aligning then mirroring
equals mirroring then aligning - so it can be applied to already-aligned data.
"""
from __future__ import annotations

import re

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone

SWAP_LABELS = {"left_hand": "right_hand", "right_hand": "left_hand"}


def mirror_index(ch_names: list[str]) -> np.ndarray:
    """Index array that swaps each 10-20 electrode with its mirror (odd number <-> even number).

    Midline electrodes ('z') and electrodes without a partner stay where they are.
    """
    lookup = {n.upper(): i for i, n in enumerate(ch_names)}
    perm = np.arange(len(ch_names))
    for i, name in enumerate(ch_names):
        m = re.fullmatch(r"([A-Za-z]+)(\d+)", name.strip().rstrip("."))
        if not m:
            continue
        prefix, num = m.group(1), int(m.group(2))
        partner = f"{prefix}{num + 1 if num % 2 else num - 1}".upper()
        if partner in lookup:
            perm[i] = lookup[partner]
    return perm


def mirror(X: np.ndarray, y: np.ndarray, perm: np.ndarray):
    """Mirrored copies of the trials, with left/right labels swapped."""
    return X[:, perm, :], np.array([SWAP_LABELS.get(v, v) for v in y])


class MirrorAugmented(BaseEstimator, ClassifierMixin):
    """Wrap any classifier: train on the original trials plus their mirrored copies.

    Only the training data is augmented; prediction is unchanged.
    """

    def __init__(self, base, ch_names):
        self.base = base
        self.ch_names = ch_names

    def fit(self, X, y):
        perm = mirror_index(list(self.ch_names))
        Xm, ym = mirror(X, y, perm)
        self.model_ = clone(self.base).fit(np.concatenate([X, Xm]), np.concatenate([y, ym]))
        self.classes_ = getattr(self.model_, "classes_", np.unique(y))
        self.n_pairs_ = int((perm != np.arange(len(perm))).sum() // 2)
        return self

    def predict(self, X):
        return self.model_.predict(X)

    @property
    def steps(self):        # so pipelines.model_size can count the wrapped model's weights
        return getattr(self.model_, "steps", [])

    @property
    def n_params_(self):
        return getattr(self.model_, "n_params_", None)
