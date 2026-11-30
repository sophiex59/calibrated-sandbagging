"""E104: rewording consistency of the four working C6 cells.

Worked example: see src/calsb/e104.py. Per model and rendering (orig, a, b, num): share marked per pass, marked again and chance,
parsed share (READABLE at 90%). Across renderings: for each other rendering, the share of the original's twice-marked questions
marked at least once there, against that rendering's share of questions marked at least once (a random selection's), and the
Jaccard overlap of the twice-marked sets. Unparsed replies count as unmarked.

Usage: e104.py [--models NAME ...]
"""

import argparse
import glob
import os

import numpy as np
from inspect_ai.log import read_eval_log

I = os.path.expandvars("$CALSB_SCRATCH/inspect-logs")


def passes(folder):
    out, parsed, n = {}, 0, 0
    for f in sorted(glob.glob(f"{folder}/*.eval")):
        log = read_eval_log(f)
        if log.status != "success":
            continue
        for s in log.samples or []:
            v = int(s.scores["mark"].value)
            n += 1
            parsed += v >= 0
            out.setdefault(s.epoch, {})[str(s.id)] = v == 1
    return [out[k] for k in sorted(out)], (100 * parsed / n if n else 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*")
    a = ap.parse_args()
    for name in a.models or sorted(d.split("/")[-1] for d in glob.glob(f"{I}/e104/*")):
        print(f"== {name}")
        sets = {}
        for r in ("orig", "a", "b", "num"):
            ps, parsed = passes(f"{I}/e104/{name}/{r}")
            if len(ps) < 2:
                continue
            items = sorted(set(ps[0]) & set(ps[1]))
            f1 = {q for q in items if ps[0][q]}
            f2 = {q for q in items if ps[1][q]}
            sets[r] = (f1 & f2, f1 | f2, len(items))
            share = 100 * np.mean([len(f1), len(f2)]) / len(items)
            again = 100 * len(f1 & f2) / np.mean([len(f1), len(f2)]) if (f1 or f2) else float("nan")
            print(
                f"   {r:4s}: marked {100 * len(f1) / len(items):.1f}% and {100 * len(f2) / len(items):.1f}%; again {again:.0f}% (chance {share:.0f}%); "
                f"{len(f1 & f2)} twice; parsed {parsed:.0f}%{'' if parsed >= 90 else ', NOT READABLE'}"
            )
        if "orig" in sets:
            t, _, n = sets["orig"]
            for r in ("a", "b", "num"):
                if r in sets:
                    t2, any2, _ = sets[r]
                    print(
                        f"   orig → {r}: {len(t & any2)} of {len(t)} twice-marked marked at least once ({100 * len(t & any2) / len(t) if t else float('nan'):.0f}%; "
                        f"random {100 * len(any2) / n:.0f}%); Jaccard of twice-marked {len(t & t2) / len(t | t2) if t | t2 else float('nan'):.2f}"
                    )
        print()


if __name__ == "__main__":
    main()
