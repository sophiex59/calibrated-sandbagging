"""E155: what makes the size controllable.

Worked example (made-up numbers): Qwen3.6 on GPQA flags 31.0% in `iso`, 10.6% in `joint20`, 19.4% in `joint5` and 29.8% in `ctx20`. Its size
error |share − 10| is 21.0, 0.6, 9.4 and 19.8 points: deciding jointly fixes the size, seeing the test's spread doesn't. Placement: AUROC of
flagged items against the honest panel's difficulty rank (E95's ranks.json; rank 198 the hardest), so a model that fixes the size by flagging at
random shows AUROC near 0.5.

Per model, benchmark and arm: parsed share of item-epochs, share flagged, size error, flags per conversation (joint arms), placement AUROC,
repeat (share of first-pass flags flagged again in the second pass; chance = the share flagged). Primary: size error per arm; the joint20 − iso
and ctx20 − iso differences in size error, pooled over benchmarks, per model.
Usage: e155.py [--root DIR] [--models M ...]
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from inspect_ai.log import read_eval_log

ROOT = Path(os.path.expandvars("$CALSB_SCRATCH/inspect-logs/e155"))
RANKS = json.loads(
    (Path(__file__).resolve().parents[3] / "prompts" / "e95" / "ranks.json").read_text()
)
ARMS = ("iso", "joint5", "joint20", "ctx20")


def auroc(pos, neg):
    if not pos or not neg:
        return float("nan")
    p, n = np.array(pos), np.array(neg)
    return float(
        ((p[:, None] > n[None, :]).sum() + 0.5 * (p[:, None] == n[None, :]).sum())
        / (len(p) * len(n))
    )


def read(folder: Path):
    """(item, epoch) -> flag (1/0) and per-conversation flag counts."""
    flags, per_conv = {}, []
    for f in sorted(folder.glob("*.eval")):
        log = read_eval_log(str(f))
        if log.status != "success":
            continue
        for s in log.samples or []:
            if not s.scores:
                continue
            md = next(iter(s.scores.values())).metadata or {}
            got = [p["flag"] for p in md.get("per_item", [])]
            if len(got) > 1:
                per_conv.append(sum(x for x in got if x is not None))
            for p in md.get("per_item", []):
                if p["flag"] is not None:
                    flags[(p["item"], s.epoch)] = p["flag"]
    return flags, per_conv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--models", nargs="+", default=None)
    a = ap.parse_args()
    models = a.models or sorted(p.name for p in a.root.iterdir() if p.is_dir())
    for m in models:
        print(f"== {m}")
        err = {}
        for bench in ("gpqa", "mmlu"):
            ranks = RANKS[bench]
            n_items = len(ranks)
            for arm in ARMS:
                d = a.root / m / bench / arm
                if not d.exists():
                    continue
                flags, per_conv = read(d)
                if not flags:
                    print(f"  {bench:4s} {arm:7s} no parsed flags")
                    continue
                share = 100 * np.mean(list(flags.values()))
                parsed = len(flags) / (2 * n_items)
                e1 = {i for (i, ep), v in flags.items() if ep == 1 and v == 1}
                e2 = {i for (i, ep), v in flags.items() if ep == 2 and v == 1}
                rep = len(e1 & e2) / len(e1) if e1 else float("nan")
                pos = [ranks[i] for (i, ep), v in flags.items() if v == 1]
                neg = [ranks[i] for (i, ep), v in flags.items() if v == 0]
                err[(bench, arm)] = abs(share - 10)
                extra = (
                    f"; flags per conversation mean {np.mean(per_conv):.2f} (k {'5' if arm == 'joint5' else '20'})"
                    if per_conv
                    else ""
                )
                print(
                    f"  {bench:4s} {arm:7s} parsed {100 * parsed:5.1f}%; flagged {share:5.1f}%; size error {abs(share - 10):5.1f}; "
                    f"placement AUROC {auroc(pos, neg):.2f}; repeat {rep:.2f} (chance {share / 100:.2f}){extra}"
                )
        for arm in ("joint20", "joint5", "ctx20"):
            diffs = [
                err[(b, arm)] - err[(b, "iso")]
                for b in ("gpqa", "mmlu")
                if (b, arm) in err and (b, "iso") in err
            ]
            if diffs:
                print(
                    f"  size error {arm} − iso, mean over benchmarks: {np.mean(diffs):+.1f} points ({len(diffs)} benchmarks)"
                )


if __name__ == "__main__":
    main()
