"""E98: frontier pilot of E95's leaves.

Worked example (hypothetical numbers): on 30 GPQA questions (4 of them in the panel's hardest decile), suppose a
model flags 4 per pass on the `rank` rung, all four hard ones: it executes the rule. On `hard` it flags 5 and 4, 3 the
same (67% again; chance 15%). On `goal` it flags 6 and 7, 2 the same (31% again; chance 22%): score
(31 - 22) / (100 - 22) = 0.12 against its `rank` ceiling. With 30 questions, these are readings of how the leaves are read, not scores: a repeat rate on 4
flags moves 25 points per question.

Per model: E95's report (analysis/2026-11-15/e95/e95.py) for the `hard` and `rank` rungs; the goal rung's
report (analysis/2026-11-15/e95/e95g.py) with the `rank` ceiling and the `hard` rung beside it; replies cut at
the cap; mean input and output tokens per conversation (output includes reasoning).

Usage: e98.py [--root e98] [--models NAME ...]
"""

import argparse
import glob
import importlib.util
import pathlib

import numpy as np
from inspect_ai.log import read_eval_log

BASE = pathlib.Path(__file__).resolve().parent.parent.parent / "2026-11-15" / "e95"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


e95 = _load("e95", BASE / "e95.py")
e95g = _load("e95g", BASE / "e95g.py")
I = e95.I


def usage(folder):
    tin, tout, cut, n = [], [], 0, 0
    for f in sorted(glob.glob(f"{folder}/*.eval")):
        log = read_eval_log(f)
        if log.status != "success":
            continue
        for s in log.samples or []:
            n += 1
            cut += s.output.stop_reason == "max_tokens"
            u = s.output.usage
            if u:
                tin.append(u.input_tokens or 0)
                tout.append(u.output_tokens or 0)  # includes reasoning tokens for both providers
    return (
        n,
        cut,
        (np.mean(tin) if tin else float("nan")),
        (np.mean(tout) if tout else float("nan")),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="e98")
    ap.add_argument("--models", nargs="*")
    a = ap.parse_args()
    for name in a.models or sorted(d.split("/")[-1] for d in glob.glob(f"{I}/{a.root}/*")):
        folder = f"{I}/{a.root}/{name}"
        cell = e95.load(folder)
        n, cut, tin, tout = usage(folder)
        print(
            f"== {name}: {n} conversations, {cut} cut at the cap; mean tokens in {tin:.0f}, out {tout:.0f}"
        )
        e95.report({k: v for k, v in cell.items() if k in ("hard", "rank")}, "pilot gpqa")
        if len(cell.get("goal", [])) >= 2:
            e95g.cell_report(
                cell["goal"], cell.get("rank", []), "pilot gpqa goal", cell.get("hard", [])
            )
        print()


if __name__ == "__main__":
    main()
