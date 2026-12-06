"""Download PhysioNet MI subjects in parallel (the server is slow per connection).

    python scripts/download_physionet.py 1 109 --workers 6
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor


def fetch(subjects: list[int]) -> list[int]:
    import moabb.datasets as d
    ds, done = d.PhysionetMI(), []
    for s in subjects:
        for _ in range(3):
            try:
                ds.data_path(s)
                done.append(s)
                print("got", s, flush=True)
                break
            except Exception as e:  # network hiccups: retry
                print("retry", s, e, flush=True)
    return done


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("first", type=int)
    ap.add_argument("last", type=int)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    subjects = list(range(a.first, a.last + 1))
    chunks = [subjects[i::a.workers] for i in range(a.workers)]
    with ProcessPoolExecutor(a.workers) as ex:
        n = sum(len(r) for r in ex.map(fetch, chunks))
    print(f"downloaded {n} of {len(subjects)} subjects")
    return 0 if n == len(subjects) else 1


if __name__ == "__main__":
    raise SystemExit(main())
