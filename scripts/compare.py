"""Compare every method against a reference with a paired test across held-out subjects.

    python scripts/compare.py results/BNCI2014_001_per_subject.csv

Writes <name>_comparison.md (a table for the README) and <name>_comparison.png.
Wilcoxon signed-rank test, paired by subject: does method A beat method B for the same people?
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402


def label(pipeline: str, aligned: bool) -> str:
    return f"{pipeline}{' + EA' if aligned else ''}"


def fmt_p(p) -> str:
    return "-" if p is None else "<0.001" if p < 0.001 else f"{p:.3f}"


def main(path: str, reference: str = "CSP+LDA") -> int:
    r = pd.read_csv(path)
    r["method"] = [label(p, a) for p, a in zip(r.pipeline, r.aligned, strict=True)]
    wide = r.pivot_table(index="subject", columns="method", values="accuracy")
    ref = reference if reference in wide else wide.columns[0]
    stats = r.groupby("method").agg(mean=("accuracy", "mean"), std=("accuracy", "std"),
                                    worst=("accuracy", "min"), ms=("ms_per_trial", "mean"),
                                    params=("n_params", "median"), n=("subject", "nunique"))
    partial = stats.index[stats.n < stats.n.max()]
    if len(partial):  # a run still in progress: compare only methods tested on every person
        print(f"skipping (not all subjects yet): {', '.join(partial)}")
        stats = stats.drop(partial)
    rows = []
    for m in stats.sort_values("mean", ascending=False).index:
        both = wide[[m, ref]].dropna()
        p = None
        if m != ref and len(both) >= 5 and (both[m] != both[ref]).any():
            p = wilcoxon(both[m], both[ref]).pvalue
        s = stats.loc[m]
        rows.append(f"| {m} | {s['mean'] * 100:.1f}% | {s['std'] * 100:.1f} | {s['worst'] * 100:.1f}% | "
                    f"{(s['mean'] - stats.loc[ref, 'mean']) * 100:+.1f} | "
                    f"{fmt_p(p)} | {int(s['params']):,} | {s['ms']:.2f} ms | {int(s['n'])} |")
    head = (f"| Method | Mean accuracy | Std | Worst person | vs {ref} (points) | p (Wilcoxon) "
            "| Weights | Time/trial | Subjects |")
    md = [head,
          "|---|---|---|---|---|---|---|---|---|", *rows]
    stem = Path(path).with_suffix("").as_posix().replace("_per_subject", "")
    Path(f"{stem}_comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    order = stats.sort_values("mean").index
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(order) + 1.2))
    colors = ["#d9480f" if "mirror" in m else "#1f5fbf" if "EA" in m else "#9bb7e0" for m in order]
    ax.barh(range(len(order)), stats.loc[order, "mean"], xerr=stats.loc[order, "std"], color=colors,
            error_kw={"ecolor": "#666", "capsize": 2, "lw": 0.8})
    ax.scatter(stats.loc[order, "worst"], range(len(order)), marker="|", color="k", s=120,
               zorder=3, label="worst person")
    ax.set_yticks(range(len(order)), order)
    ax.axvline(0.5, ls="--", color="#555", lw=1)
    ax.set_xlim(0.4, 1.0)
    ax.set_xlabel("accuracy on an unseen person (mean ± std across subjects)")
    ax.set_title(f"{Path(stem).name}: leave-one-subject-out, no calibration")
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(f"{stem}_comparison.png", dpi=130)
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
