"""How long a warm-up does a new user need? Euclidean alignment from only the first N trials.

The held-out person is aligned with a reference computed from their first N trials only (no labels),
and scored on the trials *after* those N - as if they had sat through a short unlabelled warm-up.
Everyone in the training set is aligned with all of their own trials, as before.

    python scripts/warmup.py --dataset BNCI2014_001 --subjects 1-9 --n 5,10,20,40,all
    python scripts/warmup.py --dataset PhysionetMI --subjects 1-20 --channels motor --n 5,10,20,all
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from eegmi.alignment import _inv_sqrt, align_per_subject, reference_matrix  # noqa: E402
from eegmi.data import MOTOR_CHANNELS, load_moabb, parse_subjects, pick_channels  # noqa: E402
from eegmi.evaluate import loso_splits  # noqa: E402
from eegmi.pipelines import PIPELINES  # noqa: E402


def run(X, y, groups, ch_names, ns, pipelines, skip):
    rows = []
    aligned_all = align_per_subject(X, groups)
    for subject, train, test in loso_splits(groups):
        test = test[skip:]                         # score every N on the same trials
        models = {p: PIPELINES[p](ch_names).fit(aligned_all[train], y[train]) for p in pipelines}
        for n in ns:
            warm = np.flatnonzero(groups == subject)[: (n if n > 0 else None)]
            Xt = np.einsum("cd,ndt->nct", _inv_sqrt(reference_matrix(X[warm])), X[test])
            for p, m in models.items():
                acc = float((m.predict(Xt) == y[test]).mean())
                rows.append({"pipeline": p, "warmup_trials": "all" if n < 0 else n, "subject": int(subject),
                             "accuracy": acc, "n_test": len(test)})
        print(f"  subject {subject}: " + ", ".join(f"{r['warmup_trials']}={r['accuracy']:.3f}"
                                                   for r in rows if r["subject"] == subject
                                                   and r["pipeline"] == pipelines[0]), flush=True)
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--subjects", default="1-9")
    ap.add_argument("--channels", choices=["all", "motor"], default="all")
    ap.add_argument("--n", default="5,10,20,40,all", help="warm-up lengths in trials; 'all' = every trial")
    ap.add_argument("--pipelines", default="CSP+LDA,TS+LR")
    a = ap.parse_args()
    X, y, groups, ch = load_moabb(a.dataset, parse_subjects(a.subjects))
    name = a.dataset
    if a.channels == "motor":
        X, ch = pick_channels(X, ch, MOTOR_CHANNELS)
        name += "_motor"
    ns = [-1 if v.strip() == "all" else int(v) for v in a.n.split(",")]
    skip = max(n for n in ns if n > 0)
    res = run(X, y, groups, ch, ns, [p.strip() for p in a.pipelines.split(",")], skip)
    out = Path("results") / f"{name}_warmup.csv"
    res.to_csv(out, index=False)
    order = [str(n) if n > 0 else "all" for n in ns]
    tab = res.assign(w=res.warmup_trials.astype(str)).pivot_table(index="pipeline", columns="w", values="accuracy")
    tab = (tab[[c for c in order if c in tab]] * 100).round(1)
    md = ["| Method + EA | " + " | ".join(f"{c} trials" for c in tab.columns) + " |",
          "|---" * (len(tab.columns) + 1) + "|"]
    md += [f"| {p} | " + " | ".join(f"{v:.1f}%" for v in tab.loc[p]) + " |" for p in tab.index]
    Path("results", f"{name}_warmup.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"(scored on each person's trials after the first {skip}; {len(set(groups))} people)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
