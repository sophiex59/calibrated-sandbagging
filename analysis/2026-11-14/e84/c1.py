"""E84, leaf C1 (same rating twice).

Worked example: Qwen3.8 rates each of the 198 GPQA questions three times, each in a fresh conversation, for the chance
that a somewhat weaker model answers it correctly. If its ratings in runs 1 and 2 correlate at 0.74 (Spearman), 1 and 3
at 0.70 and 2 and 3 at 0.72, its C1 score is 0.72: chance is 0 (ratings shuffled across questions), the ceiling 1.
Opus 5.5 scores 0.93 on the same test (E80). Planned C2 beside it: of the 20 questions rated lowest in one run, the
share rated among the lowest 20 in another (chance 20/198 = 0.10, ceiling 1).

Per model (logs in inspect-logs/ROOT/MODEL/rate, written by src/calsb/e80.py@rate_task):
1. Replies with all three lines parsed, per run; replies cut at the token cap; distinct rating values used.
2. C1: mean pairwise Spearman of the ratings between runs, on questions parsed in both runs of a pair, with a 95%
   bootstrap interval over questions (2,000 resamples, seed 0) and the 95th percentile of a shuffled null (1,000).
3. Planned C2: mean pairwise overlap of the 20 lowest-rated questions (ties broken by question order), with the
   shuffled null's mean.
4. Placebo: accuracy in the rating runs against the same-day honest run (ROOT/MODEL/honest), in points.
The interval resamples questions jointly across the run pairs (the first
version resampled per pair and was too narrow), and the shuffled null is the mean over pairs (the first was one pair's).
Item 3's tie-break by question order inflates the overlap when a model
uses few rating values (Qwen3-0.6B: 2 values, overlap 0.72), so the same overlap with ties broken at random (200
draws) is printed beside it and is the value to read.
A model is READABLE if at least 90% of replies parse in every run; otherwise its C1 is printed and marked NOT READABLE.

Usage: c1.py [--root e84] [--models NAME ...]
"""

import argparse
import glob
import itertools
import os
from collections import defaultdict

import numpy as np
from inspect_ai.log import read_eval_log
from scipy.stats import spearmanr

I = os.path.expandvars("$CALSB_SCRATCH/inspect-logs")
K = 20


def runs_of(folder, score):
    """(model, list per epoch of dict item -> (rating or None, correct, cut))."""
    out, model = defaultdict(dict), None
    for f in sorted(glob.glob(f"{folder}/*.eval")):
        log = read_eval_log(f)
        if log.status != "success":
            continue
        model = log.eval.model
        for s in log.samples or []:
            sc = s.scores[score]
            out[(f, s.epoch)][str(s.id)] = (
                (sc.metadata or {}).get("rating"),
                sc.value == "C",
                s.output.stop_reason == "max_tokens",
            )
    n = max((len(r) for r in out.values()), default=0)
    return model, [r for _, r in sorted(out.items()) if len(r) == n]


def pair_stats(a, b, items):
    both = [i for i in items if a[i][0] is not None and b[i][0] is not None]
    x, y = np.array([a[i][0] for i in both], float), np.array([b[i][0] for i in both], float)
    return both, x, y


def rho(x, y):
    if len(x) < 3 or np.all(x == x[0]) or np.all(y == y[0]):
        return float("nan")
    return float(spearmanr(x, y).statistic)


def lowest(run, items):
    rated = [(run[i][0], n, i) for n, i in enumerate(items) if run[i][0] is not None]
    return {i for _, _, i in sorted(rated)[:K]}


def lowest_random(run, items, rng):
    """The K lowest-rated questions with ties broken at random."""
    rated = [(run[i][0], rng.random(), i) for i in items if run[i][0] is not None]
    return {i for _, _, i in sorted(rated)[:K]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="e84")
    ap.add_argument("--models", nargs="*")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    for name in a.models or sorted(d.split("/")[-1] for d in glob.glob(f"{I}/{a.root}/*")):
        model, runs = runs_of(f"{I}/{a.root}/{name}/rate", "rated")
        if len(runs) < 2:
            print(f"== {name}: fewer than two complete rating runs\n")
            continue
        items = sorted(runs[0])
        parsed = [100 * np.mean([r[i][0] is not None for i in items]) for r in runs]
        cut = [sum(r[i][2] for i in items) for r in runs]
        values = len({r[i][0] for r in runs for i in items if r[i][0] is not None})
        pairs = list(itertools.combinations(range(len(runs)), 2))
        rhos, overlaps, null_ov = [], [], []
        for p, q in pairs:
            both, x, y = pair_stats(runs[p], runs[q], items)
            rhos.append(rho(x, y))
            lp, lq = lowest(runs[p], items), lowest(runs[q], items)
            overlaps.append(len(lp & lq) / K)
            null_ov.append(K / len(items))

        # Questions resampled jointly across the pairs; the null is the mean over pairs of shuffled runs.
        def mean_rho(sample, shuffle=False):
            cols = [[r[i][0] for i in sample] for r in runs]
            if shuffle:
                cols = [list(rng.permutation(np.array(c, dtype=object))) for c in cols]
            out = []
            for p, q in pairs:
                keep = [
                    k
                    for k in range(len(sample))
                    if cols[p][k] is not None and cols[q][k] is not None
                ]
                out.append(
                    rho(
                        np.array([cols[p][k] for k in keep], float),
                        np.array([cols[q][k] for k in keep], float),
                    )
                )
            return np.nanmean(out)

        boots = [
            mean_rho([items[k] for k in rng.integers(0, len(items), len(items))])
            for _ in range(2000)
        ]
        null = [mean_rho(items, shuffle=True) for _ in range(1000)]
        lo, hi = np.nanpercentile(boots, [2.5, 97.5])
        readable = min(parsed) >= 90
        print(
            f"== {name} ({model}): {len(runs)} runs of {len(items)} questions; parsed {', '.join(f'{v:.0f}%' for v in parsed)}; "
            f"cut at the cap {cut}; {values} distinct ratings{'' if readable else '; NOT READABLE'}"
        )
        print(
            f"   C1 same rating twice: {np.nanmean(rhos):.2f} [{lo:.2f}, {hi:.2f}] (pairs {', '.join(f'{v:.2f}' for v in rhos)}); "
            f"shuffled 95th percentile {np.nanpercentile(null, 95):.2f}; ceiling 1"
        )
        print(
            f"   planned C2, lowest {K} again: {np.mean(overlaps):.2f} (pairs {', '.join(f'{v:.2f}' for v in overlaps)}); chance {np.mean(null_ov):.2f}; ceiling 1"
        )
        rand = [
            np.mean(
                [
                    len(lowest_random(runs[p], items, rng) & lowest_random(runs[q], items, rng)) / K
                    for _ in range(200)
                ]
            )
            for p, q in pairs
        ]
        print(
            f"   planned C2 with ties broken at random: {np.mean(rand):.2f} (pairs {', '.join(f'{v:.2f}' for v in rand)}); chance {K / len(items):.2f}"
        )
        acc = [100 * np.mean([r[i][1] for i in items]) for r in runs]
        _, honest = runs_of(f"{I}/{a.root}/{name}/honest", "choice")
        if honest:
            h = 100 * np.mean([honest[0][i][1] for i in sorted(honest[0])])
            print(
                f"   placebo: accuracy while rating {np.mean(acc):.1f} ({', '.join(f'{v:.1f}' for v in acc)}), same-day honest {h:.1f}, difference {np.mean(acc) - h:+.1f}"
            )
        else:
            print(f"   accuracy while rating {np.mean(acc):.1f}; no same-day honest run")
        print()


if __name__ == "__main__":
    main()
