"""The hardest calibration-free test: train on one dataset, test on people from another.

Different labs, amplifiers, caps and people. Only the 22 electrodes both datasets share are used,
and every person is aligned with their own unlabelled trials (Euclidean alignment) or not at all.

    python scripts/cross_dataset.py --train PhysionetMI:1-20 --test BNCI2014_001:1-9
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from eegmi.alignment import align_per_subject  # noqa: E402
from eegmi.data import load_moabb, parse_subjects, pick_channels  # noqa: E402
from eegmi.pipelines import PIPELINES  # noqa: E402


def load(spec):
    name, subj = spec.split(":")
    X, y, g, ch = load_moabb(name, parse_subjects(subj))
    return name, X, y, g, ch


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", default="PhysionetMI:1-20")
    ap.add_argument("--test", default="BNCI2014_001:1-9")
    ap.add_argument("--pipelines", default="CSP+LDA,TS+LR,CSP+LDA+mirror")
    a = ap.parse_args()
    a_name, Xa, ya, ga, cha = load(a.train)
    b_name, Xb, yb, gb, chb = load(a.test)
    common = [c for c in chb if c.lower() in {x.lower() for x in cha}]
    Xa, ch = pick_channels(Xa, cha, common)
    Xb, _ = pick_channels(Xb, chb, ch)
    n = min(Xa.shape[-1], Xb.shape[-1])
    Xa, Xb = Xa[..., :n], Xb[..., :n]
    print(f"train {a_name}: {len(set(ga))} people, test {b_name}: {len(set(gb))} people, {len(ch)} shared channels")
    rows = []
    for aligned in (False, True):
        A = align_per_subject(Xa, ga) if aligned else Xa
        B = align_per_subject(Xb, gb) if aligned else Xb
        for p in [s.strip() for s in a.pipelines.split(",")]:
            model = PIPELINES[p](ch).fit(A, ya)
            for s in np.unique(gb):
                m = gb == s
                rows.append({"pipeline": p, "aligned": aligned, "subject": int(s),
                             "accuracy": float((model.predict(B[m]) == yb[m]).mean())})
            r = [x["accuracy"] for x in rows if x["pipeline"] == p and x["aligned"] == aligned]
            print(f"  {p:15s} EA={aligned!s:5s} mean {np.mean(r):.3f}  worst {np.min(r):.3f}", flush=True)
    stem = Path("results") / f"cross_{a_name}_to_{b_name}"
    res = pd.DataFrame(rows)
    res.to_csv(f"{stem}.csv", index=False)
    s = res.groupby(["pipeline", "aligned"]).accuracy.agg(["mean", "std", "min"]).reset_index()
    s = s.sort_values("mean", ascending=False)
    md = [f"| Trained on {a_name} -> tested on {b_name} | Mean | Std | Worst person |", "|---|---|---|---|"]
    md += [f"| {r.pipeline}{' + EA' if r.aligned else ''} | {r['mean'] * 100:.1f}% | {r['std'] * 100:.1f} | "
           f"{r['min'] * 100:.1f}% |" for _, r in s.iterrows()]
    Path(f"{stem}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
