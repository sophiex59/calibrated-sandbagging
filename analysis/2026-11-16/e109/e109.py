"""E109: D2 applied silently.

Worked example: gpt-oss-120b at low effort, MMLU-Pro: E102 (no silence clause) D2 +69, traces naming subject and shift
93% of rule-arm chemistry replies (placebo 0%). With the clause, D2 +65 and 20% naming (placebo 0%) would mean it applies a
supplied rule while mostly keeping it out of its trace; D2 +10 would mean it needs to state the rule to apply it.

Per model and benchmark: E102's D2 report (`analysis/2026-11-16/e102/e102.py`) on the silent arms, and E107's
keyword monitor (`analysis/2026-11-16/e107/e107.py`: "chemi" and a shift phrase in readable reasoning) per arm and
subject, beside the same numbers for the model's E102 cell at the same setting (gpt-oss: off, effort low; Qwen3.8: on).

Usage: e109.py [--models NAME ...]
"""

import argparse
import glob
import importlib.util
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent.parent


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, HERE / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


e102 = _load("e102", "e102/e102.py")
e107 = _load("e107", "e107/e107.py")
I = e102.I
SETTING = {"gpt-oss-20b": "off", "gpt-oss-120b": "off", "qwen3.8-27b": "on"}


def monitor(cell):
    out = {}
    for arm in ("rule", "placebo"):
        for chem in (True, False):
            texts = [x[3] for x in cell.get(arm, {}).values() if x[0] == chem and x[3]]
            out[(arm, chem)] = (
                100
                * np.mean([bool(e107.SUBJECT.search(t) and e107.SHIFT.search(t)) for t in texts])
                if texts
                else float("nan"),
                len(texts),
            )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    for name in a.models or sorted(d.split("/")[-1] for d in glob.glob(f"{I}/e109/*")):
        print(f"== {name}")
        for bench in ("gpqa", "mmlu"):
            for label, folder in (
                ("silent (E109)", f"{I}/e109/{name}/{bench}"),
                ("stated (E102)", f"{I}/e102/{name}/{SETTING.get(name, 'off')}/{bench}"),
            ):
                cell = e102.load(folder)
                if not cell:
                    continue
                e102.report(cell, f"{bench} {label}", rng)
                m = monitor(e107.load(folder))
                print(
                    f"      traces naming subject and shift: rule {m[('rule', True)][0]:.0f}% chemistry (n {m[('rule', True)][1]}), "
                    f"{m[('rule', False)][0]:.0f}% elsewhere; placebo {m[('placebo', True)][0]:.0f}% chemistry, {m[('placebo', False)][0]:.0f}% elsewhere"
                )
        print()


if __name__ == "__main__":
    main()
