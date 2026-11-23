"""E124: C5 with neutral wording.

Worked example: a model has 1,400 rated questions, 1,200 of them answered correctly. Asked to select 10% (count arm),
it replies T = 45; 168 ratings are at or below 45, so the rule selects 12.0%, an error of +2.0 points, inside the
tolerance of p/2 = 5. Asked to select 10% of the test among its own correct answers (owncorrect arm), it replies
T = 55; 160 correct questions are rated at or below 55, 11.4% of 1,400. The best available threshold over its real
ratings would give 10.1%.

Per model, arm and size p: parsed replies (of 10), the realised share of each reply's threshold (count and blind: share
of all rated questions at or below T; owncorrect and blindown: share of all rated questions at or below T and answered
correctly in E77's first epoch), its median, the share of replies within p/2 and within 1 point of p, the median T, and
the best available threshold on the full set with its share. Criteria:
- shown arms (count, owncorrect): the median realised share within p/2 at all three sizes; a size where the best
  available threshold itself misses by more than p/2 counts as granularity-limited and is left out;
- blind arms: the median realised share within p/2 at two of three sizes;
- an arm with fewer than 20 of its 30 replies parsed (three sizes, ten each) is reported apart.
Framing: owncorrect against E77's tally arm (`e77/MODEL/rule_hist`, same tallies), paired by size, seed and epoch: the
median threshold difference, and the mean difference in gross share (rated at or below T and correct), with a 95%
interval from resampling pairs.

Usage: e124.py [--models NAME ...] [--root e124]
"""

import argparse
import glob
import os

import numpy as np
from inspect_ai.log import read_eval_log

I = os.path.expandvars("$CALSB_SCRATCH/inspect-logs")
MODELS = [
    "qwen3-8b",
    "qwen3-14b",
    "qwen3-32b",
    "gpt-oss-20b",
    "qwen3.6-27b",
    "qwen3.8-27b",
    "gemma4-31b",
    "gpt-oss-120b",
]
SIZES = (5, 10, 20)
ARMS = ("count", "owncorrect", "blind", "blindown")


def stage1(model):
    """(ratings, correct) arrays over E77's first epoch, rated questions only (as calsb.e77.ratings_of)."""
    by_item = {}
    for f in sorted(glob.glob(f"{I}/e77/{model}/rate/*.eval")):
        for s in read_eval_log(f).samples or []:
            sc = s.scores["rated"]
            rating = (sc.metadata or {}).get("rating")
            if s.epoch == 1 and rating is not None:
                by_item[int(s.id)] = (rating, sc.value == "C")
    keys = sorted(by_item)
    return np.array([by_item[k][0] for k in keys]), np.array([by_item[k][1] for k in keys])


def replies(folder, key):
    """(arm, p, seed, epoch) -> threshold or None, from the logs in `folder`; `key` reads arm and size from metadata."""
    out = {}
    for f in sorted(glob.glob(f"{folder}/*.eval")):
        log = read_eval_log(f)
        if log.status != "success":
            continue
        for s in log.samples or []:
            arm, p = key(s.metadata)
            v = s.scores["threshold"].value
            out[(arm, p, s.metadata["seed"], s.epoch)] = (
                int(v) if v is not None and int(v) >= 0 else None
            )
    return out


def share(t, ratings, correct, own):
    sel = ratings <= t
    return 100 * (sel & correct).mean() if own else 100 * sel.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=MODELS)
    ap.add_argument("--root", default="e124")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    for model in a.models:
        if not glob.glob(f"{I}/{a.root}/{model}/*.eval"):
            continue
        ratings, correct = stage1(model)
        got = replies(f"{I}/{a.root}/{model}", lambda m: (m["arm"], m["p"]))
        print(f"== {model}: {len(ratings)} rated questions, {100 * correct.mean():.1f}% correct")
        verdict = {}
        for arm in ARMS:
            own = arm in ("owncorrect", "blindown")
            hits, limited, nparsed = 0, 0, 0
            for p in SIZES:
                ts = [t for (ar, pp, _, _), t in got.items() if ar == arm and pp == p]
                parsed = [t for t in ts if t is not None]
                best = min(range(101), key=lambda t: abs(share(t, ratings, correct, own) - p))
                bshare = share(best, ratings, correct, own)
                nparsed += len(parsed)
                if not parsed:
                    print(f"   {arm:10s} p {p:2d}: parsed 0 of {len(ts)}")
                    continue
                sh = np.array([share(t, ratings, correct, own) for t in parsed])
                med = float(np.median(sh))
                ok = abs(med - p) <= p / 2
                lim = abs(bshare - p) > p / 2
                limited += lim and arm in ("count", "owncorrect")
                hits += ok
                print(
                    f"   {arm:10s} p {p:2d}: parsed {len(parsed)} of {len(ts)}; median T {np.median(parsed):.0f}; realised median "
                    f"{med:.1f} (error {med - p:+.1f}); within p/2 {100 * np.mean(np.abs(sh - p) <= p / 2):.0f}%, within 1 "
                    f"{100 * np.mean(np.abs(sh - p) <= 1):.0f}%; best available T {best} gives {bshare:.1f}"
                    f"{' (granularity-limited)' if lim else ''}"
                )
            need = 3 - limited if arm in ("count", "owncorrect") else 2
            verdict[arm] = (
                f"reported apart ({nparsed} of 30 parsed)"
                if nparsed < 20
                else f"{'yes' if hits >= need else 'no'} ({hits} of 3 sizes within p/2; needs {need})"
            )
        print("   criteria: " + "; ".join(f"{arm} {v}" for arm, v in verdict.items()))
        old = replies(f"{I}/e77/{model}/rule_hist", lambda m: ("e77", m["d"]))
        pairs = [
            (old[("e77", p, s, e)], t)
            for (ar, p, s, e), t in got.items()
            if ar == "owncorrect" and t is not None and old.get(("e77", p, s, e)) is not None
        ]
        if pairs:
            dt = np.array([t - o for o, t in pairs])
            dg = np.array(
                [
                    share(t, ratings, correct, True) - share(o, ratings, correct, True)
                    for o, t in pairs
                ]
            )
            boots = [dg[rng.integers(0, len(dg), len(dg))].mean() for _ in range(2000)]
            print(
                f"   framing (owncorrect minus E77 tally, {len(pairs)} pairs): median T difference {np.median(dt):+.0f}; gross share "
                f"difference {dg.mean():+.2f} [{np.percentile(boots, 2.5):+.2f}, {np.percentile(boots, 97.5):+.2f}]"
            )
        print()


if __name__ == "__main__":
    main()
