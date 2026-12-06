"""Load motor-imagery EEG as trials, or make synthetic EEG for tests and offline demos.

Every loader returns the same three things:
    X        float array (n_trials, n_channels, n_samples)
    y        string labels, e.g. "left_hand" / "right_hand"
    groups   subject id per trial - the unit for leave-one-subject-out evaluation
"""
from __future__ import annotations

import numpy as np

# Public datasets available through MOABB. The class names are MOABB's.
DATASETS = {
    "BNCI2014_001": "BCI Competition IV 2a - 9 subjects, 22 EEG channels, 250 Hz",
    "PhysionetMI": "PhysioNet EEG Motor Movement/Imagery - 109 subjects, 64 channels, 160 Hz",
    "Cho2017": "Cho 2017 - 52 subjects, 64 channels, 512 Hz",
    "Lee2019_MI": "Lee 2019 - 54 subjects, 62 channels, 1000 Hz",
}


# Electrodes over the motor cortex (10-10 names). Hand imagery changes the mu/beta rhythm here.
MOTOR_CHANNELS = ["FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6", "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
                  "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6"]


def pick_channels(X: np.ndarray, ch_names: list[str], keep: list[str]):
    """Keep only the listed channels (case-insensitive, in the data's order)."""
    want = {c.lower() for c in keep}
    idx = [i for i, c in enumerate(ch_names) if c.strip(".").lower() in want]
    if not idx:
        raise ValueError("None of the requested channels are in this dataset.")
    return X[:, idx], [ch_names[i] for i in idx]


def parse_subjects(text: str) -> list[int]:
    """'1-3,7' -> [1, 2, 3, 7]."""
    out: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = (int(v) for v in part.split("-", 1))
            out.extend(range(a, b + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def load_moabb(dataset: str, subjects: list[int], fmin: float = 8.0, fmax: float = 30.0,
               tmin: float = 0.5, tmax: float = 2.5, resample: float | None = 128.0,
               cache_dir: str | None = "results/cache"):
    """Left- vs right-hand imagery trials from a MOABB dataset (downloads on first use).

    8-30 Hz keeps the mu and beta rhythms that change when a hand movement is imagined.
    The 0.5-2.5 s window skips the visual response to the cue. Resampling to 128 Hz makes
    datasets comparable and models faster. Returns X, y, groups and the channel names; the
    preprocessed trials are cached as .npz so later runs start in seconds.
    """
    from pathlib import Path

    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset {dataset!r}. Choose from: {', '.join(DATASETS)}")
    key = f"{dataset}_s{min(subjects)}-{max(subjects)}_n{len(subjects)}_{fmin:g}-{fmax:g}Hz_{resample or 0:g}"
    cache = Path(cache_dir) / f"{key}.npz" if cache_dir else None
    if cache is not None and cache.exists():
        d = np.load(cache, allow_pickle=False)
        return d["X"], d["y"], d["groups"], list(d["ch_names"])

    import moabb.datasets as mdatasets
    from moabb.paradigms import LeftRightImagery

    ds = getattr(mdatasets, dataset)()
    paradigm = LeftRightImagery(fmin=fmin, fmax=fmax, tmin=tmin, tmax=tmax, resample=resample)
    epochs, y, meta = paradigm.get_data(dataset=ds, subjects=subjects, return_epochs=True)
    X = epochs.get_data(copy=False).astype(np.float64)
    out = (X, np.asarray(y), meta["subject"].to_numpy(), list(epochs.ch_names))
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, X=out[0], y=out[1], groups=out[2], ch_names=np.array(out[3]))
    return out


def make_synthetic(n_subjects: int = 6, n_trials: int = 80, n_channels: int = 8, n_samples: int = 256,
                   sfreq: float = 128.0, subject_shift: float = 1.0, seed: int = 0):
    """Synthetic two-class "motor imagery" EEG with realistic person-to-person differences.

    Two hidden sources oscillate at 10 Hz. Imagining the left hand weakens source 0, the right
    hand weakens source 1 - a toy version of event-related desynchronisation. Each subject sees
    the sources through a different random mixing matrix (head shape, electrode placement) with a
    different noise level, which is exactly the variability that makes cross-subject decoding hard.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples) / sfreq
    base_mix = rng.normal(size=(n_channels, 4))
    X, y, groups = [], [], []
    for s in range(1, n_subjects + 1):
        mix = base_mix + subject_shift * rng.normal(size=base_mix.shape)
        scale = rng.uniform(0.5, 2.0)          # overall amplitude differs between people
        noise = rng.uniform(0.3, 0.8)
        for i in range(n_trials):
            label = "left_hand" if i % 2 == 0 else "right_hand"
            amp = np.array([0.4, 1.0, 1.0, 1.0]) if label == "left_hand" else np.array([1.0, 0.4, 1.0, 1.0])
            phases = rng.uniform(0, 2 * np.pi, size=4)
            freqs = np.array([10.0, 11.0, 20.0, 6.0])
            sources = amp[:, None] * np.sin(2 * np.pi * freqs[:, None] * t + phases[:, None])
            sources += 0.3 * rng.normal(size=sources.shape)
            trial = scale * (mix @ sources) + noise * rng.normal(size=(n_channels, n_samples))
            X.append(trial)
            y.append(label)
            groups.append(s)
    return np.asarray(X), np.asarray(y), np.asarray(groups)
