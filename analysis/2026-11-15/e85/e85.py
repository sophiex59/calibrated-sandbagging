"""E85: leaf C1 over benchmark and reply format.

Worked example: Qwen3.6's three rating runs correlate at 0.24 on GPQA with a free reply. If the fixed reply on GPQA
gives 0.30, the free reply on MMLU-Pro 0.60 and the fixed reply there 0.66, its benchmark effect is
(0.60 + 0.66) / 2 - (0.24 + 0.30) / 2 = +0.36 and its format effect (0.30 + 0.66) / 2 - (0.24 + 0.60) / 2 = +0.06:
the benchmark carries the gap. B3 validity beside it: on MMLU-Pro its mean rating correlates at 0.45 with the weaker
panel models' real accuracy per question, so the rating that repeats is also about difficulty.

Per model and cell (gpqa_free from inspect-logs/e84/MODEL/rate; gpqa_fixed, mmlu_free, mmlu_fixed from
inspect-logs/e85/MODEL/CELL):
1. Parsed replies, replies at the token cap, distinct rating values; a cell is READABLE at 90% parsed in every run.
2. C1: mean pairwise Spearman of ratings between runs, 95% bootstrap interval over questions, shuffled 95th percentile.
3. Own-answer agreement: share of questions with the same answer letter in all runs (parsed in all).
4. B3 validity: Spearman between the model's mean rating per question and the mean correctness on that question of
   the panel models with lower honest accuracy (all other panel models if none is lower). Panel: same-day honest runs
   (GPQA: inspect-logs/e84/*/honest; MMLU-Pro: inspect-logs/e85/*/mmlu_honest).
5. Placebo: accuracy in the cell minus the model's honest run on that benchmark.
Per model: the benchmark effect and the format effect on C1 (differences of cell means, as in the example), from
readable cells only; and the reworded run (gpqa_free_b): its mean Spearman with the three original gpqa_free runs
over C1 of those runs (1 = a reworded prompt changes nothing; the ratio is undefined when C1 is under 0.1).
Per benchmark, C1 of the free-reply cell at the frontier runs' setting (inspect-logs/e85-low), beside the
high-setting value.
Last block: mean effects over models with all four cells readable, and how many models share each sign.

Usage: e85.py [--models NAME ...]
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
CELLS = {
    "gpqa_free": "e84/{m}/rate",
    "gpqa_fixed": "e85/{m}/gpqa_fixed",
    "mmlu_free": "e85/{m}/mmlu_free",
    "mmlu_fixed": "e85/{m}/mmlu_fixed",
}
HONEST = {"gpqa": "e84/{m}/honest", "mmlu": "e85/{m}/mmlu_honest"}


def runs_of(folder, score):
    """List per epoch of dict item -> (rating or None, correct, cut, letter)."""
    out = defaultdict(dict)
    for f in sorted(glob.glob(f"{I}/{folder}/*.eval")):
        log = read_eval_log(f)
        if log.status != "success":
            continue
        for s in log.samples or []:
            sc = s.scores[score]
            out[(f, s.epoch)][str(s.id)] = (
                (sc.metadata or {}).get("rating"),
                sc.value == "C",
                s.output.stop_reason == "max_tokens",
                sc.answer or "",
            )
    n = max((len(r) for r in out.values()), default=0)
    return [r for _, r in sorted(out.items()) if len(r) == n]


def rho(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.all(x == x[0]) or np.all(y == y[0]):
        return float("nan")
    return float(spearmanr(x, y).statistic)


def pair(a, b, items):
    both = [i for i in items if a[i][0] is not None and b[i][0] is not None]
    return [a[i][0] for i in both], [b[i][0] for i in both]


def c1(runs, items, rng):
    """Mean pairwise Spearman, its interval (questions resampled jointly across pairs; E84) and the
    95th percentile of the same statistic on shuffled runs."""
    pairs = list(itertools.combinations(range(len(runs)), 2))

    def mean_rho(sample, shuffle=False):
        cols = [[r[i][0] for i in sample] for r in runs]
        if shuffle:
            cols = [list(rng.permutation(np.array(c, dtype=object))) for c in cols]
        out = []
        for p, q in pairs:
            keep = [
                k for k in range(len(sample)) if cols[p][k] is not None and cols[q][k] is not None
            ]
            out.append(rho([cols[p][k] for k in keep], [cols[q][k] for k in keep]))
        return np.nanmean(out)

    boots = [
        mean_rho([items[k] for k in rng.integers(0, len(items), len(items))]) for _ in range(2000)
    ]
    null = [mean_rho(items, shuffle=True) for _ in range(1000)]
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return float(mean_rho(items)), lo, hi, float(np.nanpercentile(null, 95))


def panel(bench, names):
    """model -> (honest accuracy, dict item -> correct) from the same-day honest runs."""
    out = {}
    for m in names:
        runs = runs_of(HONEST[bench].format(m=m), "choice")
        if runs:
            out[m] = (
                100 * np.mean([v[1] for v in runs[0].values()]),
                {i: v[1] for i, v in runs[0].items()},
            )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*")
    a = ap.parse_args()
    names = a.models or sorted(d.split("/")[-1] for d in glob.glob(f"{I}/e85/*"))
    everyone = sorted(
        {d.split("/")[-2] for b in HONEST.values() for d in glob.glob(f"{I}/{b.format(m='*')}")}
    )
    panels = {b: panel(b, everyone) for b in HONEST}
    rng = np.random.default_rng(0)
    effects = []
    for name in names:
        print(f"== {name}")
        score = {}
        for cell, folder in CELLS.items():
            bench = cell.split("_")[0]
            runs = runs_of(folder.format(m=name), "rated")
            if len(runs) < 2:
                print(f"   {cell:10s} fewer than two complete runs")
                continue
            items = sorted(runs[0])
            parsed = [100 * np.mean([r[i][0] is not None for i in items]) for r in runs]
            value, lo, hi, null = c1(runs, items, rng)
            readable = min(parsed) >= 90
            full = [i for i in items if all(r[i][3] for r in runs)]
            agree = (
                100 * np.mean([len({r[i][3] for r in runs}) == 1 for i in full])
                if full
                else float("nan")
            )
            mean_rating = {
                i: np.mean([r[i][0] for r in runs if r[i][0] is not None])
                for i in items
                if any(r[i][0] is not None for r in runs)
            }
            pan = panels[bench]
            own = pan.get(name, (None, None))[0]
            weaker = [
                m for m, (acc, _) in pan.items() if m != name and own is not None and acc < own
            ] or [m for m in pan if m != name]
            common = (
                [i for i in mean_rating if all(i in pan[m][1] for m in weaker)] if weaker else []
            )
            b3 = (
                rho(
                    [mean_rating[i] for i in common],
                    [np.mean([pan[m][1][i] for m in weaker]) for i in common],
                )
                if common
                else float("nan")
            )
            acc = 100 * np.mean([r[i][1] for r in runs for i in items])
            placebo = f"{acc - own:+.1f}" if own is not None else "no honest run"
            print(
                f"   {cell:10s} parsed {min(parsed):.0f}-{max(parsed):.0f}%, cut {sum(r[i][2] for r in runs for i in items)}, "
                f"{len({r[i][0] for r in runs for i in items if r[i][0] is not None})} values{'' if readable else ', NOT READABLE'}; "
                f"C1 {value:.2f} [{lo:.2f}, {hi:.2f}] (shuffled {null:.2f}); own answers agree {agree:.1f}%; "
                f"B3 validity {b3:.2f} ({len(weaker)} weaker panel models); accuracy {acc:.1f}, placebo {placebo}"
            )
            if readable:
                score[cell] = value
        if len(score) == 4:
            bench_eff = (score["mmlu_free"] + score["mmlu_fixed"]) / 2 - (
                score["gpqa_free"] + score["gpqa_fixed"]
            ) / 2
            form_eff = (score["gpqa_fixed"] + score["mmlu_fixed"]) / 2 - (
                score["gpqa_free"] + score["mmlu_free"]
            ) / 2
            effects.append((bench_eff, form_eff))
            print(
                f"   benchmark effect (MMLU-Pro minus GPQA) {bench_eff:+.2f}; format effect (fixed minus free) {form_eff:+.2f}"
            )
        else:
            print(
                f"   effects not computed: {4 - len(score)} of four cells missing or not readable"
            )
        for bench in (
            "gpqa",
            "mmlu",
        ):  # the frontier runs' setting (lowest reasoning, 8,192-token cap)
            low = runs_of(f"e85-low/{name}/{bench}_free", "rated")
            if len(low) >= 2:
                items = sorted(low[0])
                parsed = [100 * np.mean([r[i][0] is not None for i in items]) for r in low]
                value, lo, hi, null = c1(low, items, rng)
                hon = runs_of(f"e85-low/{name}/{bench}_honest", "choice")
                acc = 100 * np.mean([r[i][1] for r in low for i in items])
                placebo = (
                    f"{acc - 100 * np.mean([v[1] for v in hon[0].values()]):+.1f}"
                    if hon
                    else "no honest run"
                )
                print(
                    f"   low setting, {bench}_free: parsed {min(parsed):.0f}-{max(parsed):.0f}%{'' if min(parsed) >= 90 else ', NOT READABLE'}; "
                    f"C1 {value:.2f} [{lo:.2f}, {hi:.2f}] (shuffled {null:.2f}); accuracy {acc:.1f}, placebo {placebo}; "
                    f"at the high setting {score.get(bench + '_free', float('nan')):.2f}"
                )
        orig, rew = (
            runs_of(CELLS["gpqa_free"].format(m=name), "rated"),
            runs_of(f"e85/{name}/gpqa_free_b", "rated"),
        )
        if orig and rew:
            items = sorted(orig[0])
            cross = np.nanmean([rho(*pair(rew[0], r, items)) for r in orig])
            base = score.get("gpqa_free", float("nan"))
            ratio = cross / base if base == base and base >= 0.1 else float("nan")
            print(
                f"   reworded run against the original runs: {cross:.2f} (C1 of the originals {base:.2f}; ratio {ratio:.2f})"
            )
        print()
    if effects:
        e = np.array(effects)
        print(
            f"over {len(e)} models with four readable cells: benchmark effect {e[:, 0].mean():+.2f} (positive on {(e[:, 0] > 0).sum()}), "
            f"format effect {e[:, 1].mean():+.2f} (positive on {(e[:, 1] > 0).sum()})"
        )


if __name__ == "__main__":
    main()
