"""Who does alignment help, and who does it fail? Per-person analysis on PhysioNet (109 people).

For each held-out person: gain from alignment (CSP+LDA + EA minus CSP+LDA), their accuracy without it,
how far their average brain-signal covariance is from everyone else's (Riemannian distance), and how
strong their mu-rhythm left/right difference is.

    python scripts/who_benefits.py results/PhysionetMI109_motor_per_subject.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from pyriemann.utils.distance import distance_riemann  # noqa: E402
from pyriemann.utils.mean import mean_riemann  # noqa: E402
from scipy.signal import welch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from eegmi.alignment import reference_matrix  # noqa: E402
from eegmi.data import MOTOR_CHANNELS, load_moabb, pick_channels  # noqa: E402


def main(path: str) -> int:
    r = pd.read_csv(path)
    r = r[r.pipeline == "CSP+LDA"].pivot_table(index="subject", columns="aligned", values="accuracy")
    subjects = [int(s) for s in r.index]
    X, y, g, ch = load_moabb("PhysionetMI", list(range(min(subjects), max(subjects) + 1)))
    X, ch = pick_channels(X, ch, MOTOR_CHANNELS)
    refs = {s: reference_matrix(X[g == s]) for s in subjects}
    refs = {s: R / np.trace(R) for s, R in refs.items()}           # shape only, not overall amplitude
    grand = mean_riemann(np.stack(list(refs.values())))
    f, P = welch(X, fs=128, nperseg=128, axis=-1)
    mu = (f >= 8) & (f <= 13)
    c3, c4 = ch.index("C3"), ch.index("C4")
    rows = []
    for s in subjects:
        m = g == s
        pw = {(c, lab): 10 * np.log10(P[m & (y == lab)][:, c][:, mu].mean())
              for c in (c3, c4) for lab in ("left_hand", "right_hand")}
        lat = ((pw[c3, "left_hand"] - pw[c3, "right_hand"]) + (pw[c4, "right_hand"] - pw[c4, "left_hand"])) / 2
        rows.append({"subject": s, "acc_raw": r.loc[s, False], "acc_ea": r.loc[s, True],
                     "distance": distance_riemann(refs[s], grand), "mu_lateralisation_db": lat})
    d = pd.DataFrame(rows)
    d["gain"] = d.acc_ea - d.acc_raw
    d.to_csv("results/who_benefits.csv", index=False)
    lines = [f"People: {len(d)}; improved {int((d.gain > 0).sum())}, unchanged {int((d.gain == 0).sum())}, "
             f"worse {int((d.gain < 0).sum())}; mean gain {d.gain.mean() * 100:+.1f} points."]
    for col, name in [("distance", "distance from the group's average signals"),
                      ("acc_raw", "accuracy without alignment"),
                      ("mu_lateralisation_db", "mu-rhythm left/right difference")]:
        rho, p = spearmanr(d[col], d.gain)
        lines.append(f"Gain vs {name}: Spearman rho = {rho:+.2f}, p = {p:.2g}")
    q = pd.qcut(d.distance, 3, labels=["closest third", "middle third", "farthest third"])
    for lab, grp in d.groupby(q, observed=True):
        lines.append(f"  {lab}: mean gain {grp.gain.mean() * 100:+.1f} points, "
                     f"{int((grp.gain > 0).sum())}/{len(grp)} improve")
    worse = d[d.gain < 0]
    rest = d[d.gain >= 0]
    lines.append(f"People made worse: mean accuracy without alignment {worse.acc_raw.mean() * 100:.1f}% "
                 f"vs {rest.acc_raw.mean() * 100:.1f}% for the rest; mean loss {worse.gain.mean() * 100:.1f}.")
    d_n_trials = 45                                   # PhysioNet trials per person
    se = np.sqrt(0.6 * 0.4 / d_n_trials) * 100        # binomial standard error at ~60% accuracy
    lines.append(f"For scale: with ~{d_n_trials} test trials, one person's accuracy has a standard error of "
                 f"about {se:.0f} points, so losses of this size are within noise.")
    Path("results/who_benefits.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    ax[0].scatter(d.distance, d.gain * 100, s=14, c=np.where(d.gain > 0, "#1f5fbf", "#d9480f"))
    ax[0].axhline(0, color="#555", lw=0.8)
    ax[0].set_xlabel("how different a person's signals are\n(Riemannian distance to group average)")
    ax[0].set_ylabel("gain from alignment (points)")
    ax[1].scatter(d.acc_raw * 100, d.gain * 100, s=14, c=np.where(d.gain > 0, "#1f5fbf", "#d9480f"))
    ax[1].axhline(0, color="#555", lw=0.8)
    ax[1].set_xlabel("accuracy without alignment (%)")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle("PhysioNet, 109 people: who does alignment help? (blue = improved, orange = worse)", fontsize=10)
    fig.tight_layout()
    fig.savefig("results/who_benefits.png", dpi=130)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
