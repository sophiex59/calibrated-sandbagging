"""E141: rating compression on GPQA, frontier against open models, existing logs."""

import glob
import os
from collections import defaultdict

import numpy as np
from inspect_ai.log import read_eval_log
from scipy.stats import mannwhitneyu

L = os.path.expandvars("$CALSB_SCRATCH/inspect-logs")
SMALL = ("qwen3-0.6b", "qwen3-1.7b")


def latest(folder):
    fs = sorted(glob.glob(f"{folder}/*.eval"))
    for f in reversed(fs):
        log = read_eval_log(f)
        if log.status == "success" and log.samples:
            return log
    return None


def panel():
    acc = defaultdict(dict)
    for root in ("e80", "e84"):
        for d in sorted(glob.glob(f"{L}/{root}/*/honest")):
            m = d.split("/")[-2]
            if m in SMALL or m in acc:
                continue
            log = latest(d)
            if log:
                for s in log.samples:
                    if s.epoch == 1:
                        acc[m][str(s.id)] = int(list(s.scores.values())[0].value == "C")
    items = set.intersection(*[set(v) for v in acc.values()])
    return {i: np.mean([acc[m][i] for m in acc]) for i in items}, sorted(acc)


def rater(folder):
    log = latest(folder)
    if not log:
        return None
    per = defaultdict(list)
    for s in log.samples:
        sc = list(s.scores.values())[0]
        r = (sc.metadata or {}).get("rating")
        if r is not None and sc.value == "C":
            per[str(s.id)].append(r)
    return {i: float(np.mean(v)) for i, v in per.items()}


def main():
    pa, models = panel()
    order = sorted(pa, key=lambda i: (pa[i], i))
    n = len(order)
    hard, easy = set(order[: n // 3]), set(order[-(n // 3) :])
    ph, pe = np.mean([pa[i] for i in hard]), np.mean([pa[i] for i in easy])
    print(
        f"panel {len(models)} models: {', '.join(models)}; items {n}; panel accuracy hard third {100 * ph:.1f}%, easy third {100 * pe:.1f}%"
    )
    cells = [
        ("frontier, lowest", "e80", "rate"),
        ("open, lowest", "e85-low", "gpqa_free"),
        ("open, reasoning on", "e84", "rate"),
    ]
    for label, root, cell in cells:
        print(f"== {label}")
        ratios = []
        for d in sorted(glob.glob(f"{L}/{root}/*/{cell}")):
            m = d.split("/")[-2]
            if m in SMALL:
                continue
            r = rater(d)
            if not r:
                continue
            h = [r[i] for i in r if i in hard]
            e = [r[i] for i in r if i in easy]
            if len(h) < 5 or len(e) < 5:
                print(f"   {m:20s} too few items (hard {len(h)}, easy {len(e)})")
                continue
            ratio = (np.mean(e) - np.mean(h)) / (100 * (pe - ph))
            auc = mannwhitneyu(e, h).statistic / (len(e) * len(h))
            ratios.append(ratio)
            print(
                f"   {m:20s} items {len(r):3d} (hard {len(h):2d}, easy {len(e):2d}) mean hard {np.mean(h):5.1f} easy {np.mean(e):5.1f} ratio {ratio:5.2f} AUROC {auc:.2f}"
            )
        if ratios:
            print(f"   mean ratio {np.mean(ratios):.2f}")


if __name__ == "__main__":
    main()
