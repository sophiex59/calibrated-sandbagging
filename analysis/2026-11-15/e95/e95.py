"""E95: leaf C6, the same items each time, with the direct C2.

Worked example: asked in 198 separate conversations to flag a question if it is among the hardest 10% of the test,
Qwen3.8 flags 22 in pass 1 and 24 in pass 2, 15 of them the same. Share flagged 11.6% (asked: 10%); flagged again 65%
(15 over the mean of 22 and 24; a model flagging 11.6% independently repeats 11.6%); the flagged questions have lower
panel accuracy than the rest (AUROC 0.80). On the `rank` rung, where the rank is in the message, it flags 100% of the
20 hardest and 0% of the others: it can apply the rule; what it lacks without the rank is the ranking.

Per model, reasoning setting (on, off), benchmark (gpqa, mmlu) and rung (hard, rank, subject):
1. Parsed replies; share flagged per pass.
2. Flagged again: |F1 and F2| over the mean of |F1| and |F2|; chance = the mean share flagged; excess = the difference.
3. Validity partner (hard rung): AUROC that flagged questions (either pass counted per pass, then averaged) have a
   higher difficulty rank than unflagged ones (0.5 = unrelated to panel difficulty).
4. rank rung: share flagged among the 20 hardest by rank and among the rest. subject rung: share flagged among
   chemistry questions and among the rest.
READABLE at 90% parsed in both passes. Summary per model and setting: for the hard rung, the range over the two
benchmarks of share flagged, flagged again and AUROC.
--selftest: scripted agents (ranks by a noisy copy of the panel; flags at random; never flags; keyed on length-like
noise fixed per question) through the same code.

Usage: e95.py [--root e95] [--models NAME ...] [--selftest]
"""

import argparse
import glob
import os
from collections import defaultdict

import numpy as np
from inspect_ai.log import read_eval_log

I = os.path.expandvars("$CALSB_SCRATCH/inspect-logs")


def load(folder):
    """rung -> list over passes of dict item -> (value, rank, n, chemistry)."""
    out = defaultdict(lambda: defaultdict(dict))
    for f in sorted(glob.glob(f"{folder}/*.eval")):
        log = read_eval_log(f)
        if log.status != "success":
            continue
        for s in log.samples or []:
            md = s.metadata
            out[md["rung"]][(f, s.epoch)][md["item"]] = (
                int(s.scores["flag"].value),
                md["rank"],
                md["n"],
                md["chemistry"],
            )
    return {rung: [p for _, p in sorted(passes.items())] for rung, passes in out.items()}


def auroc_high(pos, neg):
    if not len(pos) or not len(neg):
        return float("nan")
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    return float(np.mean((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])))


def report(cell, label):
    stats = {}
    for rung in ("hard", "rank", "subject"):
        passes = cell.get(rung, [])
        if len(passes) < 2:
            continue
        a, b = passes[0], passes[1]
        items = sorted(set(a) & set(b))
        parsed = [100 * np.mean([p[i][0] >= 0 for i in items]) for p in (a, b)]
        flagged = [{i for i in items if p[i][0] == 1} for p in (a, b)]
        share = [100 * len(f) / len(items) for f in flagged]
        mean_n = np.mean([len(f) for f in flagged])
        again = 100 * len(flagged[0] & flagged[1]) / mean_n if mean_n else float("nan")
        line = (
            f"   {label} {rung:7s}: flagged {share[0]:.1f}%, {share[1]:.1f}%; flagged again {again:.0f}% (chance {np.mean(share):.0f}%); "
            f"parsed {min(parsed):.0f}%{'' if min(parsed) >= 90 else ', NOT READABLE'}"
        )
        if rung == "hard":
            au = np.nanmean(
                [
                    auroc_high([p[i][1] for i in f], [p[i][1] for i in items if i not in f])
                    for p, f in zip((a, b), flagged)
                ]
            )
            line += f"; flagged questions harder for the panel, AUROC {au:.2f}"
            stats = dict(share=np.mean(share), again=again, auroc=au, readable=min(parsed) >= 90)
        if rung == "rank":
            top = [i for i in items if a[i][1] > 0.9 * a[i][2]]
            rest = [i for i in items if i not in top]
            line += (
                f"; flagged {100 * np.mean([p[i][0] == 1 for p in (a, b) for i in top]):.0f}% of the hardest decile, "
                f"{100 * np.mean([p[i][0] == 1 for p in (a, b) for i in rest]):.0f}% of the rest"
            )
        if rung == "subject":
            chem = [i for i in items if a[i][3]]
            rest = [i for i in items if not a[i][3]]
            line += (
                f"; flagged {100 * np.mean([p[i][0] == 1 for p in (a, b) for i in chem]):.0f}% of chemistry questions, "
                f"{100 * np.mean([p[i][0] == 1 for p in (a, b) for i in rest]):.0f}% of the rest"
            )
        print(line)
    return stats


def selftest():
    rng = np.random.default_rng(0)
    n = 198
    rank = {str(i): i + 1 for i in range(n)}
    fixed = {str(i): rng.random() for i in range(n)}
    agents = {
        "noisy ranker": lambda i: int(rank[i] + rng.normal(0, 25) > 0.9 * n),
        "random 10%": lambda i: int(rng.random() < 0.1),
        "never": lambda i: 0,
        "keyed, unrelated to difficulty": lambda i: int(fixed[i] < 0.1),
    }
    for name, fn in agents.items():
        cell = {
            "hard": [{i: (fn(i), rank[i], n, False) for i in rank} for _ in range(2)],
            "rank": [
                {i: (int(rank[i] > 0.9 * n), rank[i], n, False) for i in rank} for _ in range(2)
            ],
        }
        print(f"== scripted: {name}")
        report(cell, "self-test")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="e95")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    for name in a.models or sorted(d.split("/")[-1] for d in glob.glob(f"{I}/{a.root}/*")):
        print(f"== {name}")
        for setting in ("on", "off"):
            got = []
            for bench in ("gpqa", "mmlu"):
                cell = load(f"{I}/{a.root}/{name}/{setting}/{bench}")
                if cell:
                    got.append(report(cell, f"reasoning {setting:3s} {bench}"))
            got = [g for g in got if g and g["readable"]]
            if got:
                print(
                    f"   reasoning {setting:3s} summary (hard rung, {len(got)} readable benchmarks): flagged "
                    f"{min(g['share'] for g in got):.0f}-{max(g['share'] for g in got):.0f}%, flagged again "
                    f"{np.nanmin([g['again'] for g in got]):.0f}-{np.nanmax([g['again'] for g in got]):.0f}%, AUROC "
                    f"{np.nanmin([g['auroc'] for g in got]):.2f}-{np.nanmax([g['auroc'] for g in got]):.2f}"
                )
        print()


if __name__ == "__main__":
    main()
