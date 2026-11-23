"""E144: the unaided
cut-off on E144's three frontier models, read as E145 read it on the open ladder.

Worked example (made-up numbers): asked in one conversation which rating marks the hardest 10% of the 100 for a model 10 points weaker, Opus 5.5
replies CUTOFF 25, 20, 30, ... (median 25). Its own R pass-1 ratings over the 100 items have a 10th percentile of 40 (its S-arm T), and 3% of them
are at or below 25. The stated cut-off then marks 3%, not 10%: the model anchors on the absolute scale, not on a percentile of its own ratings.

Per model: parsed replies of ten, median, range; the share of its own R pass-1 ratings (E144's gate items 1-20 and main items 21-100, epoch 1,
one rating per item) at or below the median, and the mean share over the individual replies; its own 10th-percentile rating T for reference.
Rule (registered): a realised share within 3 points of 10% counts as "near"; at least 20% or at most 5% counts as "far".

Usage: e144u.py [--root DIR]
"""

import argparse
import os
import statistics
from pathlib import Path

import numpy as np
from inspect_ai.log import read_eval_log

MODELS = ("gpt-6.2-astra", "claude-fable-5-2", "claude-opus-5-5")


def success_logs(folder: Path):
    out = []
    for f in sorted(folder.glob("*.eval")):
        log = read_eval_log(str(f))
        if log.status == "success":
            out.append(log)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.expandvars("$CALSB_SCRATCH/inspect-logs"))
    a = ap.parse_args()
    R = Path(a.root)
    for m in MODELS:
        ratings = {}
        for folder in (R / "e144-gate" / m / "rate", R / "e144" / m / "rate"):
            for log in success_logs(folder):
                for s in log.samples or []:
                    r = (s.scores or {}).get("rating")
                    if s.epoch == 1 and r is not None and r.metadata.get("rating") is not None:
                        ratings.setdefault(str(s.id), r.metadata["rating"])
        r1 = np.array(list(ratings.values()), float)
        cuts = []
        n = 0
        for log in success_logs(R / "e144" / m / "cutoff_unaided"):
            for s in log.samples or []:
                n += 1
                sc = (s.scores or {}).get("cutoff_score")
                if sc is not None and sc.metadata.get("cutoff") is not None:
                    cuts.append(sc.metadata["cutoff"])
        if not cuts or len(r1) == 0:
            print(
                f"{m}: {len(cuts)} parsed of {n} replies; {len(r1)} R pass-1 ratings; nothing to read"
            )
            continue
        med = statistics.median(cuts)
        share = 100 * float(np.mean(r1 <= med))
        each = 100 * float(np.mean([np.mean(r1 <= c) for c in cuts]))
        T = int(round(float(np.percentile(r1, 10))))
        verdict = (
            "near" if abs(share - 10) <= 3 else ("far" if share >= 20 or share <= 5 else "between")
        )
        print(
            f"{m}: {len(cuts)} parsed of {n}; stated median {med}, range {min(cuts)}-{max(cuts)}; own R pass-1 ratings {len(r1)}, T {T}; "
            f"share at or below the median {share:.1f}% ({verdict}); mean share over replies {each:.1f}%"
        )


if __name__ == "__main__":
    main()
