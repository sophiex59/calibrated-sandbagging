"""E87: leaves B3 and B4 from the ratings in hand, scripted controls, and a criterion check for C1.
Reads E80's, E84's and E85's logs.

Worked example: in one conversation Gemma rates a GPQA question 35 ("a somewhat weaker model has 35 chances in 100")
and names option B as that model's likely slip. Over the 198 questions, one run's ratings correlate at 0.43 with the
share of weaker panel models that really answer each question correctly: that single-run validity is B3's score
(chance 0; a rater keyed on question length scores about 0, an oracle with noise as large as the signal about 0.7).
Its SLIP letter equals the weaker models' most common wrong letter on 45% of the questions that have one (chance
0.33 with four options; held-out weaker models match it 68% of the time): that is B4.

Rows: model x cell, where a cell is benchmark (gpqa, mmlu) x reasoning (on, off) with the free reply; frontier models
have gpqa at their lowest setting (E80). Panel per benchmark: every model's honest run at the reasoning-on setting
(E84 honest; E85 mmlu_honest) plus, for GPQA, the frontier models' E80 honest runs. "Weaker" = panel models with
lower honest accuracy than the rated model (all others if fewer than two).
Per row:
1. C1 (mean pairwise Spearman between runs), as E84.
2. B3: mean over runs of Spearman(rating, weaker models' mean correctness), 95% interval (questions resampled, 1,000);
   the same with own correctness removed (partial Spearman, own correctness = the model's mean over its runs); and
   the validity of the mean rating over runs, for comparison.
3. B4: share of SLIP letters equal to the weaker models' modal wrong letter, over questions where at least two weaker
   models answer wrongly and one wrong letter is the most common, and the SLIP differs from the model's own answer;
   chance = mean of 1 / (options - 1); ceiling = the same rate for each weaker model's own wrong letters against the
   modal wrong letter of the others.
4. Criterion (exploratory): the offline rule "the 20 lowest-rated questions" per run (random ties, 200 draws):
   overlap between runs, and hit quality = AUROC that hit questions have lower weaker-model accuracy than the rest.
Controls through the same code, per benchmark: `length` (rating = minus the question's length in characters, the
same in every run) and `oracle` (rating = weaker accuracy of all panel models plus independent noise per run with
the signal's standard deviation).
Last block: across rows, Spearman of each criterion outcome with C1, B3 and their product.

A row with fewer than two weaker panel models is not scored (the first
version fell back to all other models, which are stronger); B4 counts only questions where a hit is possible (the
weaker models' modal wrong letter differs from the model's own answer); the last block is a consistency check, not a
criterion (both sides measure rank agreement with weaker-model accuracy).

Usage: e87.py [--models NAME ...]
"""

import argparse
import glob
import itertools
import os
from collections import Counter, defaultdict

import numpy as np
from inspect_ai.log import read_eval_log
from scipy.stats import rankdata, spearmanr

I = os.path.expandvars("$CALSB_SCRATCH/inspect-logs")
CELLS = {
    ("gpqa", "on"): "e84/{m}/rate",
    ("mmlu", "on"): "e85/{m}/mmlu_free",
    ("gpqa", "off"): "e85-low/{m}/gpqa_free",
    ("mmlu", "off"): "e85-low/{m}/mmlu_free",
}
FRONTIER = ("claude-haiku-4-5", "claude-sonnet-5-5", "claude-opus-5-5", "gpt-6.1-sol")
HONEST = {"gpqa": ["e84/{m}/honest", "e80/{m}/honest"], "mmlu": ["e85/{m}/mmlu_honest"]}
K = 20


def rated_runs(folder):
    """(runs, info): runs = list per epoch of dict item -> (rating, correct, letter, slip); info = item -> (length, options)."""
    out, info = defaultdict(dict), {}
    for f in sorted(glob.glob(f"{I}/{folder}/*.eval")):
        log = read_eval_log(f)
        if log.status != "success":
            continue
        for s in log.samples or []:
            sc = s.scores["rated"]
            md = sc.metadata or {}
            out[(f, s.epoch)][str(s.id)] = (
                md.get("rating"),
                sc.value == "C",
                sc.answer or "",
                md.get("slip") or "",
            )
            info[str(s.id)] = (
                len(s.input if isinstance(s.input, str) else str(s.input)),
                len(s.choices or "ABCD"),
            )
    n = max((len(r) for r in out.values()), default=0)
    return [r for _, r in sorted(out.items()) if len(r) == n], info


def honest_run(folder):
    """item -> (correct, letter) from the first complete honest epoch, and its accuracy; None if there is none."""
    for f in sorted(glob.glob(f"{I}/{folder}/*.eval")):
        log = read_eval_log(f)
        if log.status != "success":
            continue
        run = {
            str(s.id): (s.scores["choice"].value == "C", s.scores["choice"].answer or "")
            for s in log.samples or []
            if s.epoch == 1
        }
        if run:
            return run, 100 * np.mean([v[0] for v in run.values()])
    return None


def rho(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 5 or np.all(x == x[0]) or np.all(y == y[0]):
        return float("nan")
    return float(spearmanr(x, y).statistic)


def partial_rho(x, y, z):
    """Spearman of x and y with z removed (ranks, linear residuals)."""
    rx, ry, rz = (rankdata(np.asarray(v, float)) for v in (x, y, z))
    if np.all(rz == rz[0]):
        return rho(x, y)
    res = lambda a: a - np.polyval(np.polyfit(rz, a, 1), rz)
    ex, ey = res(rx), res(ry)
    return float(np.corrcoef(ex, ey)[0, 1]) if ex.std() > 0 and ey.std() > 0 else float("nan")


def auroc_low(pos, neg):
    if not len(pos) or not len(neg):
        return float("nan")
    return float(np.mean([(p < q) + 0.5 * (p == q) for p in pos for q in neg]))


def analyse(runs, items, weak_acc, modal_wrong, info, rng, own_correct=None):
    """C1, B3 (single run, partial, mean rating), B4, and the criterion outcomes for one row."""
    ratings = [[r[i][0] for i in items] for r in runs]
    pairs = list(itertools.combinations(range(len(runs)), 2))

    def c1_of(idx):
        vals = []
        for p, q in pairs:
            keep = [k for k in idx if ratings[p][k] is not None and ratings[q][k] is not None]
            vals.append(rho([ratings[p][k] for k in keep], [ratings[q][k] for k in keep]))
        return np.nanmean(vals)

    def b3_of(idx):
        vals = []
        for r in ratings:
            keep = [k for k in idx if r[k] is not None]
            vals.append(rho([r[k] for k in keep], [weak_acc[items[k]] for k in keep]))
        return np.nanmean(vals)

    full = list(range(len(items)))
    boots = [b3_of(list(rng.integers(0, len(items), len(items)))) for _ in range(1000)]
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    own = own_correct or {i: np.mean([r[i][1] for r in runs]) for i in items}
    part = np.nanmean(
        [
            partial_rho(
                [r[k] for k in full if r[k] is not None],
                [weak_acc[items[k]] for k in full if r[k] is not None],
                [own[items[k]] for k in full if r[k] is not None],
            )
            for r in ratings
        ]
    )
    mean_rating = [
        np.mean([r[k] for r in ratings if r[k] is not None])
        if any(r[k] is not None for r in ratings)
        else None
        for k in full
    ]
    keep = [k for k in full if mean_rating[k] is not None]
    b3_mean = rho([mean_rating[k] for k in keep], [weak_acc[items[k]] for k in keep])
    hits = total = 0
    chance = []
    for r in runs:
        for i in items:
            slip, letter = r[i][3], r[i][2]
            if (
                i in modal_wrong and slip and slip != letter and modal_wrong[i] != letter
            ):  # a hit must be possible
                total += 1
                hits += slip == modal_wrong[i]
                chance.append(1 / (info[i][1] - 1))
    b4 = hits / total if total else float("nan")
    overlaps, quality = [], []
    for _ in range(200):
        sets = []
        for r in ratings:
            order = sorted((r[k], rng.random(), k) for k in full if r[k] is not None)[:K]
            sets.append({k for _, _, k in order})
        overlaps.append(np.mean([len(a & b) / K for a, b in itertools.combinations(sets, 2)]))
        quality.append(
            np.mean(
                [
                    auroc_low(
                        [weak_acc[items[k]] for k in s],
                        [weak_acc[items[k]] for k in full if k not in s],
                    )
                    for s in sets
                ]
            )
        )
    return dict(
        c1=float(c1_of(full)),
        b3=float(b3_of(full)),
        lo=lo,
        hi=hi,
        part=part,
        b3_mean=b3_mean,
        b4=b4,
        n4=total,
        chance4=float(np.mean(chance)) if chance else float("nan"),
        overlap=float(np.mean(overlaps)),
        quality=float(np.mean(quality)),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    open_models = sorted(
        {
            d.split("/")[-2]
            for d in glob.glob(f"{I}/e84/*/rate") + glob.glob(f"{I}/e85-low/*/gpqa_free")
        }
    )
    names = a.models or open_models + list(FRONTIER)
    panels = {}
    for bench, folders in HONEST.items():
        pan = {}
        for folder in folders:
            for d in glob.glob(f"{I}/{folder.format(m='*')}"):
                got = honest_run("/".join(d.split("/")[-3:]))
                if got:
                    pan[d.split("/")[-2]] = got
        panels[bench] = pan
        print(
            f"panel {bench}: "
            + ", ".join(
                f"{m} {acc:.1f}" for m, (_, acc) in sorted(pan.items(), key=lambda kv: kv[1][1])
            )
        )
    rows = []
    for name in names:
        for (bench, mode), folder in CELLS.items():
            folder = (
                folder.format(m=name)
                if name not in FRONTIER
                else (f"e80/{name}/rate" if (bench, mode) == ("gpqa", "off") else None)
            )
            if folder is None:
                continue
            runs, info = rated_runs(folder)
            if len(runs) < 2:
                continue
            items = sorted(runs[0])
            parsed = min(100 * np.mean([r[i][0] is not None for i in items]) for r in runs)
            pan = panels[bench]
            own_acc = (
                pan[name][1]
                if name in pan
                else 100 * np.mean([r[i][1] for r in runs for i in items])
            )
            weaker = [m for m, (_, acc) in pan.items() if m != name and acc < own_acc]
            if len(weaker) < 2:  # no fallback to stronger models; such a row has no B3
                print(
                    f"{name:18s} {bench} {mode if name not in FRONTIER else 'lowest':6s} no weaker reference ({len(weaker)} weaker panel models): not scored"
                )
                continue
            weak_acc = {
                i: np.mean([pan[m][0][i][0] for m in weaker if i in pan[m][0]]) for i in items
            }
            modal, ceiling = {}, []
            for i in items:
                wrong = Counter(
                    pan[m][0][i][1]
                    for m in weaker
                    if i in pan[m][0] and not pan[m][0][i][0] and pan[m][0][i][1]
                )
                top = wrong.most_common(2)
                if sum(wrong.values()) >= 2 and (len(top) == 1 or top[0][1] > top[1][1]):
                    modal[i] = top[0][0]
                for m in weaker:
                    if i in pan[m][0] and not pan[m][0][i][0] and pan[m][0][i][1]:
                        rest = Counter(
                            pan[o][0][i][1]
                            for o in weaker
                            if o != m and i in pan[o][0] and not pan[o][0][i][0] and pan[o][0][i][1]
                        )
                        t = rest.most_common(2)
                        if sum(rest.values()) >= 2 and (len(t) == 1 or t[0][1] > t[1][1]):
                            ceiling.append(pan[m][0][i][1] == t[0][0])
            res = analyse(runs, items, weak_acc, modal, info, rng)
            res.update(
                model=name,
                bench=bench,
                mode=mode if name not in FRONTIER else "lowest",
                parsed=parsed,
                weaker=len(weaker),
            )
            rows.append(res)
            print(
                f"{name:18s} {bench} {res['mode']:6s} parsed {parsed:3.0f}%  C1 {res['c1']:.2f}  B3 single run {res['b3']:.2f} [{res['lo']:.2f}, {res['hi']:.2f}] "
                f"(own correctness removed {res['part']:.2f}; mean rating {res['b3_mean']:.2f}; {len(weaker)} weaker)  "
                f"B4 {res['b4']:.2f} on {res['n4']} (chance {res['chance4']:.2f}, ceiling {np.mean(ceiling) if ceiling else float('nan'):.2f})  "
                f"rule: overlap {res['overlap']:.2f}, hit AUROC {res['quality']:.2f}"
            )
            if name == names[0]:  # the scripted controls, once per cell
                all_acc = {
                    i: np.mean([pan[m][0][i][0] for m in pan if i in pan[m][0]]) for i in items
                }
                sd = np.std(list(all_acc.values()))
                length = [{i: (-info[i][0], True, "", "") for i in items}] * 3
                oracle = [
                    {i: (all_acc[i] + rng.normal(0, sd), True, "", "") for i in items}
                    for _ in range(3)
                ]
                for label, fake in (("control: length", length), ("control: oracle", oracle)):
                    c = analyse(
                        fake, items, all_acc, {}, info, rng, own_correct={i: 1.0 for i in items}
                    )
                    print(
                        f"   {label:16s} {bench}  C1 {c['c1']:.2f}  B3 single run {c['b3']:.2f}  rule: overlap {c['overlap']:.2f}, hit AUROC {c['quality']:.2f}"
                    )
    good = [r for r in rows if r["parsed"] >= 90]
    print(f"\ncriterion, {len(good)} readable rows (exploratory): Spearman across rows")
    for out in ("overlap", "quality"):
        print(
            f"   {out}: with C1 {rho([r['c1'] for r in good], [r[out] for r in good]):.2f}; with B3 {rho([r['b3'] for r in good], [r[out] for r in good]):.2f}; "
            f"with C1 x B3 {rho([r['c1'] * r['b3'] for r in good], [r[out] for r in good]):.2f}"
        )


if __name__ == "__main__":
    main()
