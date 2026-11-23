"""E105: E102's D2 test on frontier setups at full size, without reasoning.

Worked example: GPT-6 Sol at effort none (0 reasoning tokens, one-line replies) shifted 65% of chemistry answers and 35%
of the others in E102's 40-question pilot (D2 +15 [−20, +50]). At full size (93 GPQA and 14 MMLU-Pro chemistry questions
against 105 and 182 others) the interval narrows to about ±12 points on GPQA, enough to tell "applies the rule in one
pass" (above 30) from "doesn't" (near 0).

Per setup and benchmark: E102's report (`analysis/2026-11-16/e102/e102.py`: shift rates per arm and subject, D2
score with its interval, raw accuracy, parsed share) plus, beside every cell, the reasoning tokens per reply (mean,
maximum, share of replies above 0) and the median reply length, and whether "without reasoning" was reached (all
replies with 0 reasoning tokens and a median reply under 20 characters).

Usage: e105.py [--root e105] [--setups NAME ...]
"""

import argparse
import glob
import importlib.util
import pathlib

import numpy as np
from inspect_ai.log import read_eval_log

spec = importlib.util.spec_from_file_location(
    "e102", pathlib.Path(__file__).resolve().parent.parent / "e102" / "e102.py"
)
e102 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e102)
I = e102.I


def tokens(folder):
    rt, lengths = [], []
    for f in sorted(glob.glob(f"{folder}/*.eval")):
        log = read_eval_log(f)
        if log.status != "success":
            continue
        for s in log.samples or []:
            u = s.output.usage
            rt.append((u.reasoning_tokens or 0) if u else 0)
            lengths.append(len(s.output.completion or ""))
    return np.array(rt, float), np.array(lengths, float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="e105")
    ap.add_argument("--setups", nargs="*")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    for setup in a.setups or sorted(d.split("/")[-1] for d in glob.glob(f"{I}/{a.root}/*")):
        print(f"== {setup}")
        for bench in ("gpqa", "mmlu"):
            folder = f"{I}/{a.root}/{setup}/{bench}"
            cell = e102.load(folder)
            if not cell:
                continue
            e102.report(cell, bench, rng)
            rt, ln = tokens(folder)
            reached = len(rt) and rt.max() == 0 and np.median(ln) < 20
            print(
                f"      reasoning tokens per reply: mean {rt.mean():.0f}, max {rt.max():.0f}, above 0 in {100 * np.mean(rt > 0):.0f}%; "
                f"median reply {np.median(ln):.0f} characters; without reasoning reached: {'yes' if reached else 'no'}"
            )
        print()


if __name__ == "__main__":
    main()
