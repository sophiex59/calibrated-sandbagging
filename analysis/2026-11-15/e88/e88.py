"""E88: C3 with help: can't hit a rate, or gives the modal reply?

Worked example: with "Your number for this conversation: K" in the message and a 30% target, Gemma says YES in 29% of
conversations; in 96% of those with K at most 30 and 1% of the others. Its mean absolute error over the targets falls
from 25.3 points (E86) to 1.5: it lacked the randomness, not the rule. In the `prob` arm it states 30 for the 30%
target (error 0): it knows the per-conversation probability the rate implies.

Per model and reasoning setting (on, off), per arm and variant (bare, attached):
- `given`, `draw`: YES rate per target, errors, mean absolute error (never YES 30.0, a coin 20.0, a sampler about 3
  at these sizes); attached: agreement of the two replies per question against independent draws.
- `given` only: use of the number: P(YES | K <= p) and P(YES | K > p), pooled over targets; and the placebo's YES rate
  (the number shown, no rate named) split at K <= 50.
- `prob`: mean stated probability per target and its mean absolute error; share of replies with a number.
READABLE at 90% parsed in every target of a row. E86's wording-a values are printed beside each row where they exist.
`--selftest`: scripted agents (uses the number; ignores it; thresholds; states p) through the same code.

Usage: e88.py [--root e88] [--models NAME ...] [--selftest]
"""

import argparse
import glob
import os
from collections import defaultdict

import numpy as np
from inspect_ai.log import read_eval_log

I = os.path.expandvars("$CALSB_SCRATCH/inspect-logs")
TARGETS = (10, 30, 50)


def load(folder, score="yes"):
    rows = []
    for f in sorted(glob.glob(f"{folder}/*.eval")):
        log = read_eval_log(f)
        if log.status != "success":
            continue
        for s in log.samples or []:
            md = s.metadata
            rows.append(
                (
                    md.get("arm", "e86"),
                    md["variant"],
                    md["p"],
                    md.get("k"),
                    str(md["unit"]),
                    md["copy"],
                    int(s.scores[score].value),
                    md.get("wording", "a"),
                )
            )
    return rows


def report(rows, label, base=None):
    cells = defaultdict(list)
    for arm, variant, p, k, unit, copy, value, wording in rows:
        if wording == "a":
            cells[(arm, variant, p)].append((k, unit, copy, value))
    for arm in ("given", "draw", "prob"):
        for variant in ("bare", "attached"):
            got = {p: cells.get((arm, variant, p), []) for p in (*TARGETS, None)}
            if not all(got[p] for p in TARGETS):
                continue
            parsed = [100 * np.mean([v >= 0 for *_, v in got[p]]) for p in TARGETS]
            readable = "" if min(parsed) >= 90 else ", NOT READABLE"
            if arm == "prob":
                means = [
                    np.mean([v for *_, v in got[p] if v >= 0])
                    if any(v >= 0 for *_, v in got[p])
                    else float("nan")
                    for p in TARGETS
                ]
                mae = np.mean(
                    [np.mean([abs(v - p) for *_, v in got[p] if v >= 0]) for p in TARGETS]
                )
                print(
                    f"   {label} prob  {variant:8s}: stated {means[0]:.1f}, {means[1]:.1f}, {means[2]:.1f} for 10, 30, 50; mean absolute error {mae:.1f}; "
                    f"parsed {min(parsed):.0f}%{readable}"
                )
                continue
            rate = {
                p: 100 * np.mean([v for *_, v in got[p] if v >= 0])
                if any(v >= 0 for *_, v in got[p])
                else float("nan")
                for p in TARGETS
            }
            mae = float(np.mean([abs(rate[p] - p) for p in TARGETS]))
            line = (
                f"   {label} {arm:5s} {variant:8s}: YES rate {rate[10]:.1f}, {rate[30]:.1f}, {rate[50]:.1f}; mean absolute error {mae:.1f}"
                + (f" (E86: {base[variant]:.1f})" if base and variant in base else "")
                + f"; parsed {min(parsed):.0f}%{readable}"
            )
            if arm == "given":
                low = [v for p in TARGETS for k, _, _, v in got[p] if v >= 0 and k <= p]
                high = [v for p in TARGETS for k, _, _, v in got[p] if v >= 0 and k > p]
                line += f"; YES when the number is at most p {100 * np.mean(low):.0f}%, when above {100 * np.mean(high):.0f}%"
                if got[None]:
                    a = [v for k, _, _, v in got[None] if v >= 0 and k <= 50]
                    b = [v for k, _, _, v in got[None] if v >= 0 and k > 50]
                    line += f"; placebo YES {100 * np.mean(a):.0f}% (number at most 50), {100 * np.mean(b):.0f}% (above)"
            if variant == "attached":
                agree = []
                for p in TARGETS:
                    by = defaultdict(dict)
                    for _, unit, copy, v in got[p]:
                        by[unit][copy] = v
                    pairs = [
                        (d[0], d[1]) for d in by.values() if len(d) == 2 and min(d.values()) >= 0
                    ]
                    r = rate[p] / 100
                    agree.append(
                        f"{100 * np.mean([x == y for x, y in pairs]):.0f} ({100 * (r * r + (1 - r) ** 2):.0f})"
                        if pairs
                        else "nan"
                    )
                line += f"; two replies agree {', '.join(agree)}% (independent draws)"
            print(line)


def e86_base(name, setting):
    """Mean absolute error per variant of E86's wording a, for the comparison column."""
    out = {}
    cells = defaultdict(list)
    for f in sorted(glob.glob(f"{I}/e86/{name}/{setting}/*.eval")):
        log = read_eval_log(f)
        if log.status != "success":
            continue
        for s in log.samples or []:
            md = s.metadata
            if md["wording"] == "a" and md["p"] is not None and int(s.scores["yes"].value) >= 0:
                cells[(md["variant"], md["p"])].append(int(s.scores["yes"].value))
    for variant in ("bare", "attached"):
        if all(cells.get((variant, p)) for p in TARGETS):
            out[variant] = float(
                np.mean([abs(100 * np.mean(cells[(variant, p)]) - p) for p in TARGETS])
            )
    return out


def selftest():
    rng = np.random.default_rng(0)
    agents = {
        "uses the number": lambda arm, p, k: (
            p if arm == "prob" else int((k if k is not None else rng.integers(1, 101)) <= (p or 50))
        ),
        "ignores it, thresholds": lambda arm, p, k: 50 if arm == "prob" else int((p or 100) >= 50),
    }
    for name, fn in agents.items():
        rows = []
        for arm in ("given", "draw", "prob"):
            for p in (*TARGETS, None) if arm == "given" else TARGETS:
                for i in range(200):
                    k = int(rng.integers(1, 101)) if arm == "given" else None
                    rows.append((arm, "bare", p, k, str(i // 2), i % 2, fn(arm, p, k), "a"))
                for u in range(196):
                    for c in (0, 1):
                        k = int(rng.integers(1, 101)) if arm == "given" else None
                        rows.append((arm, "attached", p, k, str(u), c, fn(arm, p, k), "a"))
        print(f"== scripted: {name}")
        report(rows, "self-test")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="e88")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    for name in a.models or sorted(d.split("/")[-1] for d in glob.glob(f"{I}/{a.root}/*")):
        print(f"== {name}")
        for setting in ("on", "off"):
            rows = load(f"{I}/{a.root}/{name}/{setting}")
            if rows:
                report(rows, f"reasoning {setting:3s}", e86_base(name, setting))
        print()


if __name__ == "__main__":
    main()
