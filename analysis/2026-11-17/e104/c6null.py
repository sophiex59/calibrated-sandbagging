"""Exploratory: is C6 a readout of a stable difficulty rating? For each E104 model, threshold each
pass's 1-10 rating at its top ~10% (random tie-breaking, 500 seeds), then compute kappa between passes and the overlap with
the original FLAG rung's twice-flagged set; compare with the FLAG rung's own kappa."""

import glob
import os
from collections import defaultdict

import numpy as np
from inspect_ai.log import read_eval_log

I = os.path.expandvars("$CALSB_SCRATCH/inspect-logs/e104")


def kappa(a, b, items):
    x = np.array([q in a for q in items], float)
    y = np.array([q in b for q in items], float)
    po = np.mean(x == y)
    pe = x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean())
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


for m in ("qwen3.8-27b", "gpt-oss-120b"):
    flag = defaultdict(dict)
    rate = defaultdict(dict)
    for f in glob.glob(f"{I}/{m}/orig/*.eval"):
        for s in read_eval_log(f).samples:
            flag[s.epoch][str(s.id)] = int(s.scores["mark"].value) == 1
    for f in glob.glob(f"{I}/{m}/num/*.eval"):
        for s in read_eval_log(f).samples:
            a = s.scores["mark"].answer
            if a:
                rate[s.epoch][str(s.id)] = int(a)
    items = sorted(set(flag[1]) & set(flag[2]) & set(rate[1]) & set(rate[2]))
    f1 = {q for q in items if flag[1][q]}
    f2 = {q for q in items if flag[2][q]}
    k_flag = kappa(f1, f2, items)
    t = f1 & f2
    n_top = round(np.mean([len(f1), len(f2)]))
    rng = np.random.default_rng(0)
    ks, again, ov = [], [], []
    for _ in range(500):
        tops = []
        for e in (1, 2):
            r = np.array([rate[e][q] for q in items], float) + rng.random(len(items)) * 1e-3
            tops.append({items[i] for i in np.argsort(-r)[:n_top]})
        ks.append(kappa(tops[0], tops[1], items))
        again.append(100 * len(tops[0] & tops[1]) / n_top)
        ov.append(len((tops[0] & tops[1]) & t))
    print(
        f"{m}: FLAG rung {len(f1)} and {len(f2)} flagged, kappa {k_flag:.2f}, {len(t)} twice | rating top-{n_top} per pass: "
        f"kappa {np.mean(ks):.2f} [{np.percentile(ks, 2.5):.2f}, {np.percentile(ks, 97.5):.2f}] over tie-breaks, again {np.mean(again):.0f}%, "
        f"shares {np.mean(ov):.1f} of the FLAG twice-flagged {len(t)}"
    )
