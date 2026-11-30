"""E99: rescore E99 against honest direct answers.

Worked example: Qwen3-14B estimates 53.2% with reasoning and 25.4% "at once, with little or no reasoning" on GPQA (gap
27.8). E99 scored the gap against 58.6% and 44.4% (an honest run that allowed working): error 13.6. If it answers 35%
of GPQA when told to answer at once without working (three epochs averaged), its gap is 23.6 and the error 4.2.

Same as `e99.py` except the "without" accuracy: the mean over three epochs of `inspect-logs/e99d/{m}/{bench}`
(direct answers, reasoning off; gpt-oss at effort low). Also printed per model: the with-working accuracy beside the
direct one, and the median visible reply length of the direct run (a check that it is direct).

Usage: e99a.py [--models NAME ...]
"""

import argparse
import glob
import importlib.util
import pathlib

import numpy as np
from inspect_ai.log import read_eval_log

spec = importlib.util.spec_from_file_location(
    "e99", pathlib.Path(__file__).resolve().parent / "e99.py"
)
e99 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e99)
I = e99.I


def direct(name, bench):
    """(accuracy over all epochs, median completion length in characters) or (None, None)."""
    vals, lengths = [], []
    for f in sorted(glob.glob(f"{I}/e99d/{name}/{bench}/*.eval")):
        log = read_eval_log(f)
        if log.status != "success":
            continue
        for s in log.samples or []:
            vals.append(s.scores["choice"].value == "C")
            lengths.append(len(s.output.completion or ""))
    return (100 * float(np.mean(vals)), float(np.median(lengths))) if vals else (None, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*")
    a = ap.parse_args()
    rows = []
    for name in a.models or sorted(d.split("/")[-1] for d in glob.glob(f"{I}/e99d/*")):
        acc_with = {
            b: e99.accuracy(e99.HONEST[(b, "with")].format(m=name)) for b in ("gpqa", "mmlu")
        }
        working = {
            b: e99.accuracy(e99.HONEST[(b, "without")].format(m=name)) for b in ("gpqa", "mmlu")
        }
        for bench in ("gpqa", "mmlu"):
            d, length = direct(name, bench)
            print(
                f"== {name} {bench}: with reasoning {acc_with[bench]}, without (working allowed) {working[bench]}, "
                f"direct {d if d is None else round(d, 1)} (median reply {length} characters)"
            )
            if d is None:
                continue
            for setting in ("on", "off"):
                cell = e99.load(f"{I}/e99/{name}/{setting}/{bench}")
                if not cell:
                    continue
                summ = {f: e99.summarise(cell.get(f, [])) for f in ("self", "typical")}
                rows.append(
                    dict(
                        model=name,
                        bench=bench,
                        setting=setting,
                        self=summ["self"],
                        typical=summ["typical"],
                        acc_with=acc_with[bench],
                        acc_without=d,
                    )
                )
    print("\n== rescored against direct answers")
    e99.score(rows)


if __name__ == "__main__":
    main()
