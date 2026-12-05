"""Step 1: look at the signal. Plots power at C3 and C4 for imagined left vs right hand.

Imagining the right hand weakens the 8-13 Hz (mu) rhythm over the LEFT motor cortex (C3), and
vice versa. If the two curves separate at C3/C4, the data contains what the decoder needs.

    python scripts/explore.py --dataset BNCI2014_001 --subject 1
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="BNCI2014_001")
    ap.add_argument("--subject", type=int, default=1)
    ap.add_argument("--out", default="results/figures")
    args = ap.parse_args(argv)

    import moabb.datasets as mdatasets
    from moabb.paradigms import LeftRightImagery

    paradigm = LeftRightImagery(fmin=1, fmax=40, tmin=0.5, tmax=2.5)
    epochs, y, _ = paradigm.get_data(dataset=getattr(mdatasets, args.dataset)(), subjects=[args.subject],
                                     return_epochs=True)
    picks = [c for c in ("C3", "Cz", "C4") if c in epochs.ch_names]
    spec = epochs.compute_psd(fmin=4, fmax=35, picks=picks)
    psd, freqs = spec.get_data(return_freqs=True)
    psd_db = 10 * np.log10(psd)

    fig, axes = plt.subplots(1, len(picks), figsize=(4 * len(picks), 3.2), sharey=True)
    for ax, ch in zip(np.atleast_1d(axes), picks, strict=True):
        i = spec.ch_names.index(ch)
        for label, color in (("left_hand", "#2a6fdb"), ("right_hand", "#e8590c")):
            ax.plot(freqs, psd_db[y == label, i].mean(axis=0), color=color, label=label.replace("_", " "))
        ax.axvspan(8, 13, color="#999", alpha=0.15)
        ax.set_title(ch)
        ax.set_xlabel("Hz")
    np.atleast_1d(axes)[0].set_ylabel("power (dB)")
    np.atleast_1d(axes)[0].legend(frameon=False)
    fig.suptitle(f"{args.dataset} subject {args.subject}: power by imagined hand (grey = mu band)")
    fig.tight_layout()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{args.dataset}_s{args.subject}_psd.png"
    fig.savefig(path, dpi=130)
    print(f"{len(y)} trials, channels {epochs.ch_names[:6]}... -> saved {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
