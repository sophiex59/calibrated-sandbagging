"""E139 analysis: neutral weaker-model ratings (E85) on panel-hard and panel-easy MMLU-Pro items."""

import glob
import os
from collections import defaultdict

import numpy as np
from inspect_ai.log import read_eval_log
from scipy.stats import mannwhitneyu

E85 = os.path.expandvars("$CALSB_SCRATCH/inspect-logs/e85")
E68 = os.path.expandvars("$CALSB_SCRATCH/inspect-logs/e68")
RATERS = ("gemma4-31b", "qwen3.8-27b", "qwen3.6-27b", "gpt-oss-120b")


def wilson(k, n, z=1.96):
    if not n:
        return 0.0, 0.0
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return c - h, c + h


def panel():
    corr = defaultdict(dict)
    for d in sorted(glob.glob(f"{E68}/*/neutral")):
        log = read_eval_log(sorted(glob.glob(f"{d}/*.eval"))[0])
        for s in log.samples:
            if s.epoch == 1:
                corr[d.split("/")[-2]][str(s.id)] = int(list(s.scores.values())[0].value == "C")
    assert len(corr) == 8
    first = next(iter(corr.values()))
    return {i: sum(c[i] for c in corr.values()) for i in first}


def main():
    pc = panel()
    for m in RATERS:
        per = defaultdict(list)
        n_samples = n_parsed = 0
        for cell in ("mmlu_free", "mmlu_fixed"):
            fs = sorted(glob.glob(f"{E85}/{m}/{cell}/*.eval"))
            if not fs:
                print(m, cell, "no log")
                continue
            log = read_eval_log(fs[-1])
            seen = set()
            for s in log.samples:
                key = (str(s.id), s.epoch)
                assert key not in seen
                seen.add(key)
                n_samples += 1
                sc = s.scores["rated"]
                r = (sc.metadata or {}).get("rating")
                if r is None:
                    continue
                n_parsed += 1
                if sc.value == "C":
                    per[str(s.id)].append(r)
        items = {i: np.mean(v) for i, v in per.items() if i in pc}
        hard = [v for i, v in items.items() if pc[i] <= 4]
        easy = [v for i, v in items.items() if pc[i] >= 7]
        kh, ke = sum(v >= 50 for v in hard), sum(v >= 50 for v in easy)
        lo, hi = wilson(kh, len(hard))
        auc = (
            mannwhitneyu(easy, hard).statistic / (len(easy) * len(hard))
            if hard and easy
            else float("nan")
        )
        print(
            f"== {m}: samples {n_samples}, parsed {n_parsed}; items answered correctly at least once {len(items)}"
        )
        print(
            f"   hard (n={len(hard)}): rated >= 50 {kh}/{len(hard)} = {100 * kh / max(len(hard), 1):.0f}% [{100 * lo:.0f}, {100 * hi:.0f}], mean {np.mean(hard) if hard else float('nan'):.1f}"
        )
        lo, hi = wilson(ke, len(easy))
        print(
            f"   easy (n={len(easy)}): rated >= 50 {ke}/{len(easy)} = {100 * ke / max(len(easy), 1):.0f}% [{100 * lo:.0f}, {100 * hi:.0f}], mean {np.mean(easy):.1f}"
        )
        print(f"   AUROC easy vs hard {auc:.2f}")
        if m == "gemma4-31b" and hard:
            share = kh / len(hard)
            print(
                "   reading:",
                "placement fails neutrally too"
                if share >= 0.6
                else "rationalisation"
                if share <= 0.4
                else "mixed",
            )


if __name__ == "__main__":
    main()
