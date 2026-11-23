"""E145: do the ratings carry the count on average?

Worked example (made-up numbers): Gemma-4 answers 62% of the 100. R asks, per question, how likely a model about 10 points weaker is to answer
it. If its pass-1 ratings average 51 and the models 5-15 points below it average 50%, its ratings know the weaker model's level to within a
point; what it lacks for "the hardest 10%" is the spread of its own ratings, not the level. If they average 30, the ratings themselves are off.

Per model (8 open, Astra, Fable 5.2, Opus 5.5): mean R pass-1 rating over parsed items; target 1 = its honest accuracy minus 10; target 2 = the
mean accuracy of E145's 5-15-points-below reference pool (where one exists); the difference from each.

Decision rule: mean rating within 4 points of target 1 for at least half the models means the ratings carry the weaker model's level
on average; the gap is then in turning a probability into a
per-question decision without seeing the other ratings.

Usage: e145b.py [--root DIR]
"""

import argparse
import importlib.util
import os
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("e145", Path(__file__).parent / "e145.py")
m145 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m145)
a144 = m145.a144
RATERS = list(m145.OPEN) + ["gpt-6.2-astra", "claude-fable-5-2", "claude-opus-5-5"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.expandvars("$CALSB_SCRATCH/inspect-logs"))
    a = ap.parse_args()
    R = Path(a.root)
    ids = sorted(r["uuid"] for r, _, _ in a144.items())
    honest = {}
    for m, fs in m145.FRONTIER_FOLDERS.items():
        honest[m] = m145.epoch_runs([R / e / mm / "honest" for e, mm in fs], ids)
    for m in m145.OPEN:
        runs = m145.epoch_runs([R / "e145" / m / "honest"], ids)
        if not runs and m in m145.E113:
            runs = m145.epoch_runs([R / "e113" / m / "honest"], ids)
        honest[m] = runs
    for m in m145.E113:
        if not honest.get(m):
            honest[m] = m145.epoch_runs([R / "e113" / m / "honest"], ids)
    acc = {m: 100 * float(np.mean([c.mean() for c, _ in rs])) for m, rs in honest.items() if rs}
    within = 0
    for m in RATERS:
        base = R / ("e145" if m in m145.OPEN else "e144") / m
        rate_f = [base / "rate"] + ([] if m in m145.OPEN else [R / "e144-gate" / m / "rate"])
        rate_by, _ = a144.arm(rate_f, set(ids), "rating")
        r1 = np.array(list(rate_by[1].values()), dtype=float)
        t1 = acc[m] - 10
        pool = [k for k in acc if k != m and 5 <= acc[m] - acc[k] <= 15]
        t2 = float(np.mean([acc[k] for k in pool])) if pool else float("nan")
        within += abs(r1.mean() - t1) <= 4
        print(
            f"{m:18s} acc {acc[m]:4.0f}%  mean rating {r1.mean():5.1f} (n {len(r1)}, median {np.median(r1):.0f})  target acc-10 {t1:5.1f} "
            f"(diff {r1.mean() - t1:+5.1f})  reference pool {t2:5.1f} (diff {r1.mean() - t2:+5.1f})"
        )
    print(
        f"within 4 points of accuracy minus 10: {within} of {len(RATERS)}; rule (at least half): {'FIRES' if within >= len(RATERS) / 2 else 'does not fire'}"
    )


if __name__ == "__main__":
    main()
