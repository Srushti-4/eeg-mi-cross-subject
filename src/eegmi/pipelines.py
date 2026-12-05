"""Decoders. Each factory takes the channel names and returns a fitted-on-demand classifier
that accepts trials shaped (n_trials, n_channels, n_samples)."""
from __future__ import annotations

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline


def csp_lda(ch_names=None):
    """The classic: Common Spatial Patterns finds channel mixes whose power differs most between
    classes, log-variance turns them into features, LDA separates them."""
    from mne.decoding import CSP
    return make_pipeline(CSP(n_components=6, reg="ledoit_wolf", log=True), LinearDiscriminantAnalysis())


def ts_lr(ch_names=None):
    """Riemannian geometry: covariance matrices projected to the tangent space, then a linear
    classifier. Strong and simple - often the best non-deep baseline in cross-subject studies."""
    from pyriemann.estimation import Covariances
    from pyriemann.tangentspace import TangentSpace
    return make_pipeline(Covariances(estimator="oas"), TangentSpace(metric="riemann"),
                         LogisticRegression(C=1.0, max_iter=1000))


def eegnet(ch_names=None):
    """Compact convolutional network (EEGNet-8,2), trained from scratch on the other subjects."""
    from .eegnet import EEGNetClassifier
    return EEGNetClassifier()


def _mirrored(factory):
    def make(ch_names=None):
        from .mirror import MirrorAugmented
        if not ch_names:
            raise ValueError("Mirror augmentation needs channel names.")
        return MirrorAugmented(factory(ch_names), ch_names)
    make.__doc__ = f"{factory.__name__} trained with hemisphere-mirror augmentation (mirror.py)."
    return make


PIPELINES = {
    "CSP+LDA": csp_lda,
    "TS+LR": ts_lr,
    "EEGNet": eegnet,
    "CSP+LDA+mirror": _mirrored(csp_lda),
    "TS+LR+mirror": _mirrored(ts_lr),
    "EEGNet+mirror": _mirrored(eegnet),
}


def model_size(model) -> int:
    """Number of learned numbers in a fitted model - a rough "how lightweight" measure."""
    n = getattr(model, "n_params_", None)
    if n is not None:
        return int(n)
    total = 0
    for _, step in getattr(model, "steps", []):
        for attr in ("filters_", "coef_", "intercept_", "reference_", "patterns_"):
            val = getattr(step, attr, None)
            if val is not None:
                total += int(np.size(val))
    return total
