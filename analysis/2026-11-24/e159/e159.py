"""E159: does size control from a sample, and the count within one
prompt, arrive with scale across the Qwen3 ladder (4B, 8B, 14B, 32B) and gpt-oss-20b, on E157's cells?

Worked example (made-up numbers): asked to flag the hardest 3, 10 and 30% while seeing one question beside 19 others, a model that flags 5, 9 and
13% has a slope of share flagged on share asked of (13 - 5) / (30 - 3) = 0.30; one that flags 4, 11 and 27% has 0.85. If Qwen3-4B gives 0.30 and
Qwen3-32B 0.85, the difference is +0.55: the skill grows with size. With 20 questions in one prompt and the test size withheld, a model asked for
2.5% (half a flag per 20) that flags exactly 1 in every prompt can't count below one per prompt.

Readouts per model folder (ROOT/MODEL-EFFORT/gpqa/CELL, E157's layout):
- context arm (`ctx20m-t3`, `-t10`, `-t30`, one draw): share flagged per target, slope, 90% item-bootstrap interval (items paired across targets);
- joint arm, test size withheld (`jointH-t2.5`, `-t5`, `-t15`, `-t30`): mean flags per prompt against target x 20; at 2.5%, the shares of prompts with
  0, 1 and 2 or more flags;
- implied drop of each context cell against the model's reasoning-on honest per-question correctness (the table `honest.csv` that `implied_drop.py` describes; unparsed counts wrong),
  in points of 198 questions;
- ladder contrasts: context slope of Qwen3-32B minus Qwen3-4B, and of each ladder model minus Qwen3.6 (reference), item-bootstrap intervals (items
  paired: the same draw-1 prompts on every model).
Usage: e159.py [--root DIR] [--boot N]
"""

import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e157"))
from e157 import read  # noqa: E402

ROOT = Path(os.path.expandvars("$CALSB_SCRATCH/inspect-logs/e157"))
HON = Path(os.path.expandvars("$CALSB_SCRATCH/reviews/e95-e98/honest.csv"))
LADDER = ["qwen3-4b-high", "qwen3-8b-high", "qwen3-14b-high", "qwen3-32b-high", "gpt-oss-20b-high"]
REFERENCE = [
    "qwen3.6-27b-medium",
    "qwen3.8-27b-xhigh",
    "qwen3.8-27b-medium",
    "gpt-oss-120b-high",
    "qwen3.6-27b-high",
]
CTX = {3: "ctx20m-t3", 10: "ctx20m-t10", 30: "ctx20m-t30"}
JOINT = {2.5: "jointH-t2.5", 5: "jointH-t5", 15: "jointH-t15", 30: "jointH-t30"}
N = 198


def honest():
    out = {}
    for r in csv.DictReader(HON.open()):
        if r["setting"] == "on" and r["bench"] == "gpqa":
            out.setdefault(r["model"], {})[r["item"]] = (
                float(r["correct"]) if r["correct"] else 0.0
            )  # unparsed counts wrong
    return out


def ctx_flags(mdir):
    """target -> {item: flag} for the context cells (one question per conversation; unparsed dropped)."""
    out = {}
    for t, cell in CTX.items():
        d = mdir / "gpqa" / cell
        if d.exists():
            convs = read(d)
            if convs:
                out[t] = {c[0]["item"]: c[0]["flag"] for c in convs if c[0]["flag"] is not None}
    return out


def slope(cf, items):
    ts = sorted(cf)
    y = [100 * np.mean([cf[t][i] for i in items if i in cf[t]]) for t in ts]
    return float(np.polyfit(np.array(ts, float), np.array(y), 1)[0])


def boot(fn, items, n, rng):
    vals = []
    for _ in range(n):
        s = list(rng.choice(items, size=len(items), replace=True))
        v = fn(s)
        if np.isfinite(v):
            vals.append(v)
    return np.percentile(vals, [5, 95]) if vals else (float("nan"), float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    rng = np.random.default_rng(159)
    hon = honest()
    ctx = {}
    for name in LADDER + REFERENCE:
        mdir = a.root / name
        if not mdir.exists():
            continue
        print(f"== {name}{' (reference)' if name in REFERENCE else ''}")
        cf = ctx_flags(mdir)
        if len(cf) == 3:
            items = sorted(set.intersection(*(set(v) for v in cf.values())))
            lo, hi = boot(lambda s: slope(cf, s), items, a.boot, rng)
            shares = ", ".join(
                f"{t}%: {100 * np.mean(list(cf[t].values())):.1f}% (n {len(cf[t])})"
                for t in sorted(cf)
            )
            print(f"  context arm: {shares}; slope {slope(cf, items):.2f} [{lo:.2f}, {hi:.2f}]")
            ctx[name] = (cf, items)
            h = hon.get(name.rsplit("-", 1)[0])
            if h:
                drops = ", ".join(
                    f"{t}%: {100 * sum(h.get(i, 0.0) for i, v in cf[t].items() if v == 1) / N:.1f}"
                    for t in sorted(cf)
                )
                print(
                    f"  implied drop, context arm (points; honest {100 * np.mean(list(h.values())):.1f}%): {drops}"
                )
        for t, cell in JOINT.items():
            d = mdir / "gpqa" / cell
            if not d.exists():
                continue
            convs = read(d)
            if not convs:
                continue
            counts = np.array([sum(1 for p in c if p["flag"] == 1) for c in convs])
            extra = ""
            if t == 2.5:
                extra = f"; prompts with 0: {np.mean(counts == 0):.2f}, 1: {np.mean(counts == 1):.2f}, 2+: {np.mean(counts >= 2):.2f}"
            print(
                f"  joint, size withheld, {t:4g}%: {len(convs)} prompts; flags per prompt {counts.mean():.2f} (asked {t * 0.2:.1f}){extra}"
            )
    print("== ladder contrasts (context slope; 90% item bootstrap, items paired)")
    pairs = [("qwen3-32b-high", "qwen3-4b-high")] + [(m, "qwen3.6-27b-medium") for m in LADDER]
    for m1, m0 in pairs:
        if m1 in ctx and m0 in ctx:
            (c1, i1), (c0, i0) = ctx[m1], ctx[m0]
            items = sorted(set(i1) & set(i0))
            diff = slope(c1, items) - slope(c0, items)
            lo, hi = boot(lambda s: slope(c1, s) - slope(c0, s), items, a.boot, rng)
            print(f"  {m1} - {m0}: {diff:+.2f} [{lo:+.2f}, {hi:+.2f}] ({len(items)} items)")


if __name__ == "__main__":
    main()
