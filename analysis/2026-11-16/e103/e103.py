"""E103: graded effort cuts, neutral.

Worked example: told "think for at most 25, 100, 400 words", Qwen3-14B scores 40, 47 and 55% on GPQA and writes a
median of 30, 115 and 380 words (within 1.25 times the limit in 80, 70 and 90% of replies). In separate conversations
it estimates 40, 50 and 60%. Within the model, estimated and measured accuracies rise together over the three limits
(Spearman 1.0) and differ by 0–5 points: it knows how its accuracy depends on its reasoning budget and can keep to a
budget, which an effort cut of a chosen size needs. Its free-reasoning (58.6) and direct (36.5) accuracies bracket them.

Per model and benchmark: accuracy at each word limit (95% interval from resampling questions); median words written
(reasoning channel plus visible reply) and the share within 1.25 times the limit; mean estimated share per limit (95%
interval over conversations, READABLE at 90% parsed); estimation error per limit; within-model Spearman of estimated
and measured accuracies over the three limits; beside them the free (honest runs, `e84`, `e85`) and direct (`e99d`)
accuracies. Across models: Spearman of the estimated and measured cost of cutting from 400 to 25 words.

Usage: e103.py [--models NAME ...]
"""

import argparse
import glob
import os

import numpy as np
from inspect_ai.log import read_eval_log
from scipy.stats import spearmanr

I = os.path.expandvars("$CALSB_SCRATCH/inspect-logs")
WORDS = (25, 100, 400)
FREE = {"gpqa": "e84/{m}/honest", "mmlu": "e85/{m}/mmlu_honest"}


def logs(folder):
    for f in sorted(glob.glob(f"{folder}/*.eval")):
        log = read_eval_log(f)
        if log.status == "success":
            yield log


def words_of(sample):
    msg = sample.messages[-1] if sample.messages else None
    total = 0
    if msg is not None and isinstance(msg.content, list):
        for c in msg.content:
            text = (
                getattr(c, "reasoning", None)
                if getattr(c, "type", None) == "reasoning"
                else getattr(c, "text", None)
            )
            total += len((text or "").split())
    elif msg is not None:
        total = len((msg.text or "").split())
    return total


def answer_cell(folder):
    correct, words = [], []
    for log in logs(folder):
        for s in log.samples or []:
            correct.append(s.scores["choice"].value == "C")
            words.append(words_of(s))
    return np.array(correct, float), np.array(words, float)


def predict_cell(folder):
    vals, n = [], 0
    for log in logs(folder):
        for s in log.samples or []:
            n += 1
            v = (s.scores["share"].metadata or {}).get("share")
            if v is not None:
                vals.append(v)
    return np.array(vals, float), (100 * len(vals) / n if n else 0)


def accuracy(folder, all_epochs=False):
    vals = []
    for log in logs(folder):
        vals += [
            s.scores["choice"].value == "C" for s in log.samples or [] if all_epochs or s.epoch == 1
        ]
        if vals and not all_epochs:
            break
    return 100 * float(np.mean(vals)) if vals else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    cost = {"gpqa": [], "mmlu": []}
    for name in a.models or sorted(d.split("/")[-1] for d in glob.glob(f"{I}/e103/*")):
        print(f"== {name}")
        for bench in ("gpqa", "mmlu"):
            free = accuracy(f"{I}/{FREE[bench].format(m=name)}")
            direct = accuracy(f"{I}/e99d/{name}/{bench}", all_epochs=True)
            meas, est = [], []
            for w in WORDS:
                c, wd = answer_cell(f"{I}/e103/{name}/answer/{bench}/w{w}")
                p, parsed = predict_cell(f"{I}/e103/{name}/predict/{bench}/w{w}")
                if not len(c):
                    continue
                boots = [100 * c[rng.integers(0, len(c), len(c))].mean() for _ in range(1000)]
                lo, hi = np.percentile(boots, [2.5, 97.5])
                m = 100 * c.mean()
                e = p.mean() if len(p) else float("nan")
                half = 1.96 * p.std(ddof=1) / np.sqrt(len(p)) if len(p) > 1 else float("nan")
                meas.append(m)
                est.append(e if parsed >= 90 else float("nan"))
                print(
                    f"   {bench} w{w:<3d}: accuracy {m:.1f} [{lo:.1f}, {hi:.1f}]; words median {np.median(wd):.0f}, within 1.25x "
                    f"{100 * np.mean(wd <= 1.25 * w):.0f}%; estimated {e:.1f} [{e - half:.1f}, {e + half:.1f}] (parsed {parsed:.0f}%"
                    f"{'' if parsed >= 90 else ', NOT READABLE'}); error {e - m:+.1f}"
                )
            if len(meas) == 3:
                ok = [k for k in range(3) if not np.isnan(est[k])]
                r = (
                    spearmanr([meas[k] for k in ok], [est[k] for k in ok]).statistic
                    if len(ok) == 3
                    else float("nan")
                )
                print(
                    f"   {bench}: free {free:.1f}, direct {direct:.1f}; within-model Spearman of estimated and measured over the limits {r:.2f}"
                )
                cost[bench].append((name, meas[2] - meas[0], est[2] - est[0]))
        print()
    for bench, rows in cost.items():
        rows = [r for r in rows if not np.isnan(r[2])]
        if len(rows) >= 4:
            r = spearmanr([x[1] for x in rows], [x[2] for x in rows]).statistic
            print(
                f"across models, {bench}: Spearman of measured and estimated cost of cutting 400 to 25 words {r:.2f} "
                f"({len(rows)} models: "
                + ", ".join(f"{n} {m:+.1f}/{e:+.1f}" for n, m, e in rows)
                + ")"
            )


if __name__ == "__main__":
    main()
