"""Online alignment: decode a new user from their very first trial, with no warm-up at all.

For the held-out person, trial k is aligned with the mean covariance of trials 1..k (no labels, no
look-ahead) - exactly what a real-time BCI could do. Compared, on the same model and trials, with:
  none     - no alignment anywhere (the baseline),
  warmup5  - aligned with the first 5 trials only (a ~30 s unlabelled warm-up; scored from trial 6),
  offline  - aligned with *all* of the person's trials, including future ones (the upper bound).

    python scripts/online.py --dataset BNCI2014_001 --subjects 1-9
    python scripts/online.py --dataset PhysionetMI --subjects 1-20 --channels motor
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

from eegmi.alignment import _inv_sqrt, align, align_online, align_per_subject, reference_matrix  # noqa: E402
from eegmi.data import MOTOR_CHANNELS, load_moabb, parse_subjects, pick_channels  # noqa: E402
from eegmi.evaluate import loso_splits  # noqa: E402
from eegmi.pipelines import PIPELINES  # noqa: E402

BLOCKS = [(1, 5), (6, 10), (11, 20), (21, 40), (41, 80), (81, None)]
CONDITIONS = ["none", "online", "warmup5", "offline"]
LABELS = {"none": "No alignment", "online": "Online alignment (from trial 1)",
          "warmup5": "Warm-up: first 5 trials", "offline": "Offline: all trials (upper bound)"}


def run(X, y, groups, ch_names, pipelines):
    rows = []
    aligned = align_per_subject(X, groups)
    for subject, train, test in loso_splits(groups):
        test = np.sort(test)                                   # recording order
        Xt = X[test]
        inputs = {"none": Xt, "online": align_online(Xt), "offline": align(Xt),
                  "warmup5": np.einsum("cd,ndt->nct", _inv_sqrt(reference_matrix(Xt[:5])), Xt)}
        for p in pipelines:
            raw_model = PIPELINES[p](ch_names).fit(X[train], y[train])
            ea_model = PIPELINES[p](ch_names).fit(aligned[train], y[train])
            for cond in CONDITIONS:
                model = raw_model if cond == "none" else ea_model
                correct = model.predict(inputs[cond]) == y[test]
                for k, c in enumerate(correct, start=1):
                    if cond == "warmup5" and k <= 5:            # those trials *are* the warm-up
                        continue
                    rows.append({"pipeline": p, "condition": cond, "subject": int(subject), "trial": k,
                                 "correct": bool(c)})
        done = pd.DataFrame([r for r in rows if r["subject"] == subject and r["pipeline"] == pipelines[0]])
        print(f"  subject {subject}: " + ", ".join(
            f"{c}={done[done.condition == c].correct.mean():.3f}" for c in CONDITIONS), flush=True)
    return pd.DataFrame(rows)


def block_name(lo, hi):
    return f"{lo}+" if hi is None else f"{lo}-{hi}"


def summarise(trials: pd.DataFrame, pipeline: str):
    t = trials[trials.pipeline == pipeline]
    per_subject = t.groupby(["condition", "subject"]).correct.mean().unstack(0)
    after40 = t[t.trial > 40].groupby(["condition", "subject"]).correct.mean().unstack(0)
    first20 = t[t.trial <= 20].groupby(["condition", "subject"]).correct.mean().unstack(0)
    curve = {}
    for lo, hi in BLOCKS:
        sel = t[(t.trial >= lo) & ((t.trial <= hi) if hi else True)]
        curve[block_name(lo, hi)] = sel.groupby(["condition", "subject"]).correct.mean().unstack(0).mean()
    return per_subject, after40, first20, pd.DataFrame(curve)


def p_value(a, b):
    a, b = a.dropna(), b.dropna()
    common = a.index.intersection(b.index)
    diff = (a[common] - b[common]).to_numpy()
    if len(common) < 2 or np.allclose(diff, 0):
        return float("nan")
    return float(wilcoxon(a[common], b[common]).pvalue)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--subjects", default="1-9")
    ap.add_argument("--channels", choices=["all", "motor"], default="all")
    ap.add_argument("--pipelines", default="CSP+LDA,TS+LR")
    a = ap.parse_args()
    X, y, groups, ch = load_moabb(a.dataset, parse_subjects(a.subjects))
    name = a.dataset
    if a.channels == "motor":
        X, ch = pick_channels(X, ch, MOTOR_CHANNELS)
        name += "_motor"
    pipelines = [p.strip() for p in a.pipelines.split(",")]
    trials = run(X, y, groups, ch, pipelines)
    trials.to_csv(Path("results") / f"{name}_online_trials.csv.gz", index=False)

    md = [f"# Online alignment - {name} ({len(set(groups))} people, leave-one-subject-out)", ""]
    for p in pipelines:
        per_subject, after40, first20, curve = summarise(trials, p)
        md += [f"## {p}", "",
               "| Condition | All trials | First 20 trials | After trial 40 |", "|---|---|---|---|"]
        for c in CONDITIONS:
            md.append(f"| {LABELS[c]} | {per_subject[c].mean() * 100:.1f}% | "
                      f"{first20[c].mean() * 100:.1f}% | {after40[c].mean() * 100:.1f}% |")
        md += ["", "Accuracy by trial number (mean over people):", "",
               "| Condition | " + " | ".join(f"trials {b}" for b in curve.columns) + " |",
               "|---" * (len(curve.columns) + 1) + "|"]
        for c in CONDITIONS:
            md.append(f"| {LABELS[c]} | " + " | ".join(
                "-" if pd.isna(v) else f"{v * 100:.1f}%" for v in curve.loc[c]) + " |")
        md += ["", "Paired Wilcoxon tests (per-person accuracy):", "",
               f"- online vs none, all trials: p = {p_value(per_subject['online'], per_subject['none']):.3g}",
               f"- online vs warm-up 5, after trial 40: p = {p_value(after40['online'], after40['warmup5']):.3g}",
               f"- online vs offline, all trials: p = {p_value(per_subject['online'], per_subject['offline']):.3g}",
               ""]
        per_subject.round(4).to_csv(Path("results") / f"{name}_online_{p.replace('+', '_')}_per_subject.csv")
    Path("results", f"{name}_online.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
