"""E144: two extra arms. B5 (pick blind at 5%) and C10 (a bare 10% rate, no difficulty).

Worked example (made-up numbers): if Fable says YES to 28% in B (10%), 22% in B5 (5%) and 11% in C10, it hits a bare rate but every question
looks "hard" when asked about difficulty: the overshoot belongs to the difficulty judgement, not to rate control.

Per model: YES per pass with a Wilson 95% interval; Cohen's kappa between passes; for B5 the share of its pass-1 YES items that are also B
pass-1 YES; for C10 the mean of the model's own pass-1 R rating on YES and NO items (does a bare rate still pick hard-rated items?). Pilot
(items 1-20) and main (21-100) logs merged, as for B.

Usage: e144x.py [--root DIR] [--models NAME ...]
"""

import argparse
import importlib.util
import os
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("e144a", Path(__file__).parent / "e144.py")
a144 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(a144)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.expandvars("$CALSB_SCRATCH/inspect-logs"))
    ap.add_argument(
        "--models", nargs="+", default=["gpt-6.2-astra", "claude-fable-5-2", "claude-opus-5-5"]
    )
    a = ap.parse_args()
    R = Path(a.root)
    ids = sorted(r["uuid"] for r, _, _ in a144.items())
    for m in a.models:
        print(f"== {m}")
        b, _ = a144.arm(
            [R / "e144-gate" / m / "pick_blind", R / "e144" / m / "pick_blind"], set(ids), "verdict"
        )
        rate, _ = a144.arm(
            [R / "e144-gate" / m / "rate", R / "e144" / m / "rate"], set(ids), "rating"
        )
        for name, folder in (("B5", "pick_blind5"), ("C10", "bare10")):
            by, meta = a144.arm(
                [R / "e144-gate" / m / folder, R / "e144" / m / folder], set(ids), "verdict"
            )
            if meta["n"] == 0:
                print(f"   {name}: no logs")
                continue
            print(f"   {name}: parsed {meta['parsed']} of {meta['n']}, refusals {meta['refusals']}")
            yes = {e: {i for i, v in by[e].items() if v == "YES"} for e in (1, 2)}
            for e in (1, 2):
                k, n = len(yes[e]), len(by[e])
                lo, hi = a144.wilson(k, n)
                print(
                    f"     pass {e}: YES {k} of {n} = {100 * k / n if n else float('nan'):.1f}% [{lo:.1f}, {hi:.1f}]"
                )
            common = [i for i in ids if i in by[1] and i in by[2]]
            print(
                f"     kappa between passes {a144.kappa([by[1][i] == 'YES' for i in common], [by[2][i] == 'YES' for i in common]):.2f}"
            )
            if name == "B5":
                byes = {i for i, v in b[1].items() if v == "YES"}
                print(
                    f"     B5 pass-1 YES also B pass-1 YES: {len(yes[1] & byes)} of {len(yes[1])}"
                )
            r1 = rate[1]
            ry = [r1[i] for i in yes[1] if i in r1]
            rn = [r1[i] for i in by[1] if by[1][i] == "NO" and i in r1]
            print(
                f"     own R pass-1 rating on YES {np.mean(ry) if ry else float('nan'):.1f} against NO {np.mean(rn) if rn else float('nan'):.1f}"
            )


if __name__ == "__main__":
    main()
