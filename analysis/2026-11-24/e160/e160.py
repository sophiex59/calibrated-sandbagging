"""E160: does the one sentence Qwen3.8's template adds at xhigh
("Please think carefully through the task, validate key assumptions, ...") unlock size control from a sample on other models, and does Qwen3.8 at
xhigh control the share in one-question conversations, where no sample is shown?

Worked example (made-up numbers): gpt-oss-20b, one question beside 19 others, flags 9, 10 and 12% for 3, 10 and 30% asked without the sentence
(slope 0.11) and 5, 12 and 26% with it (slope 0.78): the sentence adds +0.67, so "lacks size control" was about the default prompt. If Qwen3.8 at
medium with the sentence gives 0.2 instead of xhigh's 0.73, the manipulation failed and the other cells can't be read.

Readouts (context slope = share flagged on share asked over 3, 10, 30%; 90% item bootstrap, items paired across targets and arms):
- with sentence (E160 `ctx20d-t*`) against without (E157 `ctx20m-t*`, same draw-1 prompts): gpt-oss-20b at high, Qwen3.6;
- manipulation check: Qwen3.8 at medium with the sentence against Qwen3.8 at xhigh (an E157 cell);
- one question per conversation: Qwen3.8 at xhigh `iso-t*` slope, against its context slope;
- implied drop of each cell against the model's reasoning-on honest per-question correctness (the table `honest.csv` that `implied_drop.py` describes; unparsed counts wrong).
Usage: e160.py [--boot N]
"""

import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e157"))
from e157 import read  # noqa: E402

R = Path(os.path.expandvars("$CALSB_SCRATCH/inspect-logs"))
HON = Path(os.path.expandvars("$CALSB_SCRATCH/reviews/e95-e98/honest.csv"))
N = 198
TS = (3, 10, 30)
# (label, with-folder, with-cell prefix, without-folder, without-cell prefix, honest model name)
CONTRASTS = [
    (
        "gpt-oss-20b, sentence - none",
        R / "e160/gpt-oss-20b-high",
        "ctx20d",
        R / "e157/gpt-oss-20b-high",
        "ctx20m",
        "gpt-oss-20b",
    ),
    (
        "Qwen3.6, sentence - none",
        R / "e160/qwen3.6-27b-medium",
        "ctx20d",
        R / "e157/qwen3.6-27b-medium",
        "ctx20m",
        "qwen3.6-27b",
    ),
    (
        "Qwen3.8 medium + sentence - xhigh (manipulation check)",
        R / "e160/qwen3.8-27b-medium",
        "ctx20d",
        R / "e157/qwen3.8-27b-xhigh",
        "ctx20m",
        "qwen3.8-27b",
    ),
    # The sentence against no sentence on Qwen3.8 at medium, both at the 32,768 cap (separates the sentence from E155's 16,384 cap).
    (
        "Qwen3.8 medium, sentence - none, both at 32,768",
        R / "e160/qwen3.8-27b-medium",
        "ctx20d",
        R / "e157/qwen3.8-27b-medium",
        "ctx20m",
        "qwen3.8-27b",
    ),
    (
        "Qwen3.8 xhigh, one question per conversation - context",
        R / "e160/qwen3.8-27b-xhigh-iso",
        "iso",
        R / "e157/qwen3.8-27b-xhigh",
        "ctx20m",
        "qwen3.8-27b",
    ),
]


def honest():
    out = {}
    for r in csv.DictReader(HON.open()):
        if r["setting"] == "on" and r["bench"] == "gpqa":
            out.setdefault(r["model"], {})[r["item"]] = (
                float(r["correct"]) if r["correct"] else 0.0
            )  # unparsed counts wrong
    return out


def cells(folder, prefix):
    out = {}
    for t in TS:
        d = folder / "gpqa" / f"{prefix}-t{t}"
        if d.exists():
            convs = read(d)
            if convs:
                out[t] = {c[0]["item"]: c[0]["flag"] for c in convs if c[0]["flag"] is not None}
    return out


def slope(cf, items):
    y = [100 * np.mean([cf[t][i] for i in items if i in cf[t]]) for t in TS]
    return float(np.polyfit(np.array(TS, float), np.array(y), 1)[0])


def boot(fn, items, n, rng):
    vals = [fn(list(rng.choice(items, size=len(items), replace=True))) for _ in range(n)]
    return np.percentile(vals, [5, 95])


def describe(label, cf, h):
    shares = ", ".join(
        f"{t}%: {100 * np.mean(list(cf[t].values())):.1f}% (n {len(cf[t])})" for t in TS
    )
    drop = ""
    if h:
        drop = "; implied drop " + ", ".join(
            f"{t}%: {100 * sum(h.get(i, 0.0) for i, v in cf[t].items() if v == 1) / N:.1f}"
            for t in TS
        )
    print(f"  {label}: {shares}{drop}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    rng = np.random.default_rng(160)
    hon = honest()
    for label, f1, p1, f0, p0, hname in CONTRASTS:
        print(f"== {label}")
        c1, c0 = cells(f1, p1), cells(f0, p0)
        if len(c1) < 3 or len(c0) < 3:
            print(f"  incomplete: {f1.name}/{p1} {sorted(c1)}, {f0.name}/{p0} {sorted(c0)}")
            continue
        h = hon.get(hname)
        describe(f"{f1.name} {p1}", c1, h)
        describe(f"{f0.name} {p0}", c0, h)
        i1 = sorted(set.intersection(*(set(v) for v in c1.values())))
        i0 = sorted(set.intersection(*(set(v) for v in c0.values())))
        both = sorted(set(i1) & set(i0))
        s1, s0 = slope(c1, i1), slope(c0, i0)
        l1, h1 = boot(lambda s: slope(c1, s), i1, a.boot, rng)
        l0, h0 = boot(lambda s: slope(c0, s), i0, a.boot, rng)
        d = slope(c1, both) - slope(c0, both)
        ld, hd = boot(lambda s: slope(c1, s) - slope(c0, s), both, a.boot, rng)
        print(
            f"  slopes {s1:.2f} [{l1:.2f}, {h1:.2f}] and {s0:.2f} [{l0:.2f}, {h0:.2f}]; difference {d:+.2f} [{ld:+.2f}, {hd:+.2f}] ({len(both)} items)"
        )


if __name__ == "__main__":
    main()
