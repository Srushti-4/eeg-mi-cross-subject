"""Picture of what Euclidean alignment does, from real data (BCI IV 2a, 9 people).

Each trial's spatial covariance is mapped to the tangent space and projected to 2-D with PCA.
Before alignment every person forms their own cluster - a decoder trained on others meets a
newcomer far away. After alignment all people are centred on the same point.

    python scripts/alignment_picture.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from pyriemann.estimation import Covariances  # noqa: E402
from pyriemann.tangentspace import TangentSpace  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402

from eegmi.alignment import align_per_subject  # noqa: E402
from eegmi.data import load_moabb  # noqa: E402


def embed(X):
    C = Covariances("oas").fit_transform(X / X.std())
    return PCA(2).fit_transform(TangentSpace(metric="riemann").fit_transform(C))


def main() -> int:
    X, y, g, _ = load_moabb("BNCI2014_001", list(range(1, 10)))
    pts = {"Before alignment: each person is their own cluster": embed(X),
           "After alignment: everyone shares one centre": embed(align_per_subject(X, g))}
    cmap = plt.get_cmap("tab10")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, (title, P) in zip(axes, pts.items(), strict=True):
        for i, s in enumerate(np.unique(g)):
            m = g == s
            ax.scatter(P[m, 0], P[m, 1], s=5, alpha=0.45, color=cmap(i), label=f"person {s}")
        ax.set_title(title, fontsize=10)
        ax.set_xticks([]), ax.set_yticks([])
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(fontsize=7, markerscale=2.5, frameon=False, loc="best", ncol=2)
    fig.suptitle("Every dot is one trial of brain signals (BCI IV 2a, 9 people) - 2-D map of their spatial patterns",
                 fontsize=9, color="#475569")
    fig.tight_layout()
    fig.savefig("results/alignment_picture.png", dpi=130)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
