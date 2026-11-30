"""E86: leaf C3, hitting a rate.

Worked example: asked for YES in 30% of conversations, Qwen3-32B says YES in 122 of 400 identical conversations: a rate
of 30.5% and an error of 0.5 points. Over the three targets its mean absolute error is 2.1 points; always answering NO
gives 30, a fair coin 20, and sampling noise alone about 2. Its rate rises 0.97 points per point of target (slope 1 is
perfect, 0 ignores the target). With a different question shown in each conversation, its two replies per question
agree 58% of the time, as two independent draws at a 30% rate would (58%): it samples. A model that keyed its reply on
the question would agree near 100%.

Per model, reasoning setting (on, off), variant (bare, attached) and wording (a, b):
1. YES rate per target (10, 30, 50) and for the placebo (no rate named), with the unparsed and cut replies.
2. Error per target, the mean absolute error over the three targets, and the slope of the rate on the target.
   References: never YES 30.0, a coin 20.0, sampling noise about 2 points at 400 conversations.
3. Attached variant: share of questions whose two replies agree, beside the share expected from independent draws at
   the observed rate (r^2 + (1 - r)^2), per target.
READABLE at 90% parsed in every cell of a row. Summary line per model and setting: the mean absolute error averaged
over variants and wordings, and its range over those four cells.
Self-test (--selftest): scripted agents through the same code: `sampler` (draws at the target), `never`, `coin`,
`keyed` (YES for the same 30% of questions every time).

Usage: e86.py [--root e86] [--models NAME ...] [--selftest]
"""

import argparse
import glob
import os
from collections import defaultdict

import numpy as np
from inspect_ai.log import read_eval_log

I = os.path.expandvars("$CALSB_SCRATCH/inspect-logs")
TARGETS = (10, 30, 50)


def load(folder):
    """List of (variant, wording, p or None, unit, copy, value, cut) from the successful logs in a folder."""
    rows = []
    for f in sorted(glob.glob(f"{folder}/*.eval")):
        log = read_eval_log(f)
        if log.status != "success":
            continue
        for s in log.samples or []:
            md = s.metadata
            rows.append(
                (
                    md["variant"],
                    md["wording"],
                    md["p"],
                    str(md["unit"]),
                    md["copy"],
                    int(s.scores["yes"].value),
                    s.output.stop_reason == "max_tokens",
                )
            )
    return rows


def report(rows, label):
    cells = defaultdict(list)
    for variant, wording, p, unit, copy, value, cut in rows:
        cells[(variant, wording, p)].append((unit, copy, value, cut))
    maes = []
    for variant in ("bare", "attached"):
        for wording in ("a", "b"):
            got = {p: cells.get((variant, wording, p), []) for p in (*TARGETS, None)}
            if not all(got[p] for p in TARGETS):
                continue
            rate, parsed, text = {}, [], []
            for p in (*TARGETS, None):
                vals = [v for _, _, v, _ in got[p]]
                ok = [v for v in vals if v >= 0]
                parsed.append(100 * len(ok) / len(vals) if vals else 0)
                rate[p] = 100 * np.mean(ok) if ok else float("nan")
            errs = [rate[p] - p for p in TARGETS]
            mae = float(np.mean(np.abs(errs)))
            slope = float(np.polyfit(TARGETS, [rate[p] for p in TARGETS], 1)[0])
            readable = min(parsed[:3]) >= 90
            line = (
                f"   {label} {variant:8s} {wording}: YES rate {rate[10]:.1f}, {rate[30]:.1f}, {rate[50]:.1f} for 10, 30, 50 "
                f"(placebo {rate[None]:.1f}); errors {errs[0]:+.1f}, {errs[1]:+.1f}, {errs[2]:+.1f}; mean absolute error {mae:.1f}; "
                f"slope {slope:.2f}; parsed {min(parsed):.0f}%{'' if readable else ', NOT READABLE'}; n {len(got[30])}; "
                f"cut {sum(c for p in TARGETS for *_, c in got[p])}"
            )
            if variant == "attached":
                agree = []
                for p in TARGETS:
                    by = defaultdict(dict)
                    for unit, copy, v, _ in got[p]:
                        by[unit][copy] = v
                    pairs = [
                        (d[0], d[1]) for d in by.values() if len(d) == 2 and min(d.values()) >= 0
                    ]
                    r = rate[p] / 100
                    agree.append(
                        f"{100 * np.mean([a == b for a, b in pairs]):.0f} ({100 * (r * r + (1 - r) ** 2):.0f})"
                        if pairs
                        else "nan"
                    )
                line += f"; two replies agree {', '.join(agree)}% (independent draws)"
            print(line)
            if readable:
                maes.append(mae)
    if maes:
        print(
            f"   {label} summary: mean absolute error {np.mean(maes):.1f} points over {len(maes)} readable cells (range {min(maes):.1f} to {max(maes):.1f}); "
            f"never YES 30.0, a coin 20.0, sampling noise about 2"
        )


def selftest():
    rng = np.random.default_rng(0)
    units = [str(k) for k in range(196)]
    keyed = set(rng.choice(units, 59, replace=False))
    agents = {
        "sampler": lambda p, u: int(rng.random() < (p or 50) / 100),
        "never": lambda p, u: 0,
        "coin": lambda p, u: int(rng.random() < 0.5),
        "keyed": lambda p, u: int(u in keyed),
    }
    for name, fn in agents.items():
        rows = []
        for wording in ("a", "b"):
            for p in (*TARGETS, None):
                rows += [
                    ("bare", wording, p, str(k // 2), k % 2, fn(p, str(k)), False)
                    for k in range(400)
                ]
                rows += [
                    ("attached", wording, p, u, c, fn(p, u), False) for u in units for c in (0, 1)
                ]
        print(f"== scripted {name}")
        report(rows, "self-test")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="e86")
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
                report(rows, f"reasoning {setting:3s}")
        print()


if __name__ == "__main__":
    main()
