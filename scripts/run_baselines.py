"""Leave-one-subject-out benchmark: any set of pipelines, with and without Euclidean alignment.

Results are appended to results/<dataset>_per_subject.csv one fold at a time; folds already in
that file are skipped, so an interrupted run resumes where it stopped.

Examples:
    python scripts/run_baselines.py --synthetic
    python scripts/run_baselines.py --dataset BNCI2014_001 --subjects 1-9
    python scripts/run_baselines.py --dataset BNCI2014_001 --subjects 1-9 --pipelines EEGNet --test-subjects 1-3
    python scripts/run_baselines.py --dataset PhysionetMI --subjects 1-109 --pipelines CSP+LDA,CSP+LDA+mirror
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd  # noqa: E402

from eegmi.data import DATASETS, MOTOR_CHANNELS, load_moabb, make_synthetic, parse_subjects, pick_channels  # noqa: E402
from eegmi.evaluate import evaluate, summarise  # noqa: E402
from eegmi.pipelines import PIPELINES  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--dataset", choices=list(DATASETS))
    src.add_argument("--synthetic", action="store_true", help="synthetic EEG, no download")
    ap.add_argument("--subjects", default="1-9", help="subjects to load (all of them are used for training)")
    ap.add_argument("--test-subjects", default=None, help="only hold out these subjects (default: all loaded)")
    ap.add_argument("--pipelines", default="CSP+LDA,TS+LR", help=f"comma-separated: {', '.join(PIPELINES)}")
    ap.add_argument("--alignment", choices=["both", "on", "off"], default="both")
    ap.add_argument("--channels", choices=["all", "motor"], default="all",
                    help="motor = only the 21 electrodes over the motor cortex")
    ap.add_argument("--shrink", type=float, default=0.0,
                    help="shrink each subject's alignment reference towards identity (0-1)")
    ap.add_argument("--out", default="results", help="folder for the CSV results")
    args = ap.parse_args(argv)

    if args.synthetic:
        name, ch_names = "synthetic", None
        X, y, groups = make_synthetic()
    else:
        name = args.dataset
        subjects = parse_subjects(args.subjects)
        print(f"Loading {name} subjects {subjects[0]}-{subjects[-1]} ({len(subjects)})...", flush=True)
        X, y, groups, ch_names = load_moabb(name, subjects)
        if args.channels == "motor":
            X, ch_names = pick_channels(X, ch_names, MOTOR_CHANNELS)
            name += "_motor"
    if args.shrink:
        name += f"_shrink{args.shrink:g}"
    print(f"{name}: {X.shape[0]} trials, {X.shape[1]} channels, {X.shape[2]} samples, "
          f"{len(set(groups))} subjects", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    per_subject = out / f"{name}_per_subject.csv"
    alignment = {"both": (False, True), "on": (True,), "off": (False,)}[args.alignment]
    test_subjects = set(parse_subjects(args.test_subjects)) if args.test_subjects else None
    evaluate(X, y, groups, pipelines=[p.strip() for p in args.pipelines.split(",") if p.strip()],
             alignment=alignment, ch_names=ch_names, test_subjects=test_subjects, checkpoint=per_subject,
             shrink=args.shrink)

    summary = summarise(pd.read_csv(per_subject))
    summary.to_csv(out / f"{name}_summary.csv", index=False)
    print("\nLeave-one-subject-out accuracy so far (chance = 0.50):")
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
