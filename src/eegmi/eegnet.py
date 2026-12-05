"""EEGNet-8,2 (Lawhern et al., 2018) as a scikit-learn style classifier.

A compact convolutional network built for EEG:
  1. temporal convolution - learns frequency filters (like picking the mu/beta bands)
  2. depthwise spatial convolution - learns channel weightings per filter (like CSP)
  3. separable convolution - mixes the features over time
About 2-3 thousand weights, small enough for a cheap headset or a phone.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


def _build(n_channels: int, n_samples: int, n_classes: int, F1=8, D=2, F2=16, kern=64, dropout=0.25):
    import torch.nn as nn

    class EEGNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.block1 = nn.Sequential(
                nn.Conv2d(1, F1, (1, kern), padding=(0, kern // 2), bias=False),
                nn.BatchNorm2d(F1),
                nn.Conv2d(F1, F1 * D, (n_channels, 1), groups=F1, bias=False),   # depthwise spatial
                nn.BatchNorm2d(F1 * D), nn.ELU(), nn.AvgPool2d((1, 4)), nn.Dropout(dropout),
            )
            self.block2 = nn.Sequential(
                nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False),  # separable
                nn.Conv2d(F1 * D, F2, 1, bias=False),
                nn.BatchNorm2d(F2), nn.ELU(), nn.AvgPool2d((1, 8)), nn.Dropout(dropout),
            )
            import torch
            with torch.no_grad():
                n_feat = self.block2(self.block1(torch.zeros(1, 1, n_channels, n_samples))).numel()
            self.classify = nn.Linear(n_feat, n_classes)

        def forward(self, x):
            x = self.block2(self.block1(x))
            return self.classify(x.flatten(1))

    return EEGNet()


class EEGNetClassifier(BaseEstimator, ClassifierMixin):
    """fit(X, y) / predict(X) on trials shaped (n_trials, n_channels, n_samples)."""

    def __init__(self, epochs: int = 40, batch_size: int = 64, lr: float = 1e-3, seed: int = 0):
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed

    def _tensor(self, X):
        import torch
        return torch.as_tensor((X / self.scale_)[:, None].astype(np.float32))

    def fit(self, X, y):
        import torch

        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.classes_, yi = np.unique(y, return_inverse=True)
        self.scale_ = float(X.std()) or 1.0        # one global scale from the training data only
        self.model_ = _build(X.shape[1], X.shape[2], len(self.classes_))
        self.n_params_ = sum(p.numel() for p in self.model_.parameters())
        opt = torch.optim.Adam(self.model_.parameters(), lr=self.lr)
        loss_fn = torch.nn.CrossEntropyLoss()
        Xt, yt = self._tensor(X), torch.as_tensor(yi, dtype=torch.long)
        self.model_.train()
        for _ in range(self.epochs):
            for idx in np.array_split(rng.permutation(len(yt)), max(1, len(yt) // self.batch_size)):
                opt.zero_grad()
                loss = loss_fn(self.model_(Xt[idx]), yt[idx])
                loss.backward()
                opt.step()
        return self

    def predict(self, X):
        import torch

        self.model_.eval()
        with torch.no_grad():
            out = self.model_(self._tensor(X)).argmax(1).numpy()
        return self.classes_[out]
