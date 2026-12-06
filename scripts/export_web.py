"""Export per-person results and spectra as one JSON file for the portfolio demo.

    python scripts/export_web.py out.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.signal import welch  # noqa: E402

from eegmi.data import MOTOR_CHANNELS, load_moabb, parse_subjects, pick_channels  # noqa: E402

SETS = {
    "bnci": dict(csv="results/BNCI2014_001_per_subject.csv", dataset="BNCI2014_001", label="BCI IV 2a",
                 motor=False, note="BCI Competition IV 2a: 22 electrodes, 288 trials per person."),
    "physionet": dict(csv="results/PhysionetMI_motor_per_subject.csv", dataset="PhysionetMI", label="PhysioNet",
                      motor=True, note="PhysioNet MI: 21 motor electrodes, ~45 trials per person."),
}


def spectra(X, y, g, ch):
    f, P = welch(X, fs=128, nperseg=128, axis=-1)
    band = (f >= 8) & (f <= 30)
    out = {"freqs": f[band].astype(int).tolist(), "subjects": {}}
    for s in np.unique(g):
        e = {}
        for c in ("C3", "C4"):
            i = ch.index(c)
            for lab in ("left_hand", "right_hand"):
                m = (g == s) & (y == lab)
                e[f"{c}_{lab.split('_')[0]}"] = np.round(10 * np.log10(P[m][:, i][:, band].mean(0) / 1e-12), 1).tolist()
        out["subjects"][int(s)] = e
    return out


def main(path: str) -> int:
    data = {}
    for key, cfg in SETS.items():
        r = pd.read_csv(cfg["csv"])
        r["method"] = [f"{p.replace('+mirror', ' + mirror')}{' + EA' if a else ''}"
                       for p, a in zip(r.pipeline, r.aligned, strict=True)]
        wide = r.pivot_table(index="subject", columns="method", values="accuracy").dropna(axis=1)
        subjects = [int(s) for s in wide.index]
        X, y, g, ch = load_moabb(cfg["dataset"], parse_subjects(f"{min(subjects)}-{max(subjects)}"))
        if cfg["motor"]:
            X, ch = pick_channels(X, ch, MOTOR_CHANNELS)
        data[key] = {"label": cfg["label"], "note": cfg["note"], "subjects": subjects,
                     "acc": {m: wide[m].round(3).tolist() for m in wide.columns},
                     "psd": spectra(X, y, g, ch)}
        print(key, len(subjects), "people,", len(wide.columns), "methods")
    Path(path).write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
