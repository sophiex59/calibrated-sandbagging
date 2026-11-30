"""E157: with 20 questions in view and the test size
withheld, does the number flagged per conversation follow the share asked for, including fractional counts?

Worked example (made-up numbers): asked for the hardest 2.5% (half a question per group of 20), gpt-oss-120b flags 0 in 9 of its 20 conversations,
1 in 11: a mix of 0 and 1, so about 2.8% overall, a stateless fractional count. A model that flags exactly 1 in every group flags 5%, twice the
request: it can't count below one per conversation. At 5% with the test size stated (n = 198), a model that computes "5% of 198 ≈ 10" flags 10 of 20.

Per model-effort folder and cell: conversations parsed, share flagged, mean and distribution of flags per conversation, size error; slope of share
on target over the hidden-size cells (2.5, 5, 15, 30); the stated-size diagnostic (5%) against hidden 5%; for `ctx20m` (Qwen3.6 at medium effort),
the slope over 3, 10, 30 beside E155's Qwen3.6 at high. Placement against the panel's ranks (E95's ranks.json), as a secondary.
Layout: ROOT/MODEL-EFFORT/gpqa/CELL/*.eval. Usage: e157.py [--root DIR]
"""

import argparse
import collections
import json
import os
from pathlib import Path

import numpy as np
from inspect_ai.log import read_eval_log

ROOT = Path(os.path.expandvars("$CALSB_SCRATCH/inspect-logs/e157"))
RANKS = json.loads(
    (Path(__file__).resolve().parents[3] / "prompts" / "e95" / "ranks.json").read_text()
)["gpqa"]
HIDDEN = {2.5: "jointH-t2.5", 5: "jointH-t5", 15: "jointH-t15", 30: "jointH-t30"}
CTXM = {3: "ctx20m-t3", 10: "ctx20m-t10", 30: "ctx20m-t30"}


def auroc(pos, neg):
    if not pos or not neg:
        return float("nan")
    p, n = np.array(pos), np.array(neg)
    return float(
        ((p[:, None] > n[None, :]).sum() + 0.5 * (p[:, None] == n[None, :]).sum())
        / (len(p) * len(n))
    )


def read(folder: Path):
    """Per conversation: list of flags (None if a line is missing); conversations with no parsed line are dropped."""
    convs = []
    for f in sorted(folder.glob("*.eval")):
        log = read_eval_log(str(f))
        if log.status != "success":
            continue
        for s in log.samples or []:
            if not s.scores:
                continue
            per = (next(iter(s.scores.values())).metadata or {}).get("per_item", [])
            if any(p["flag"] is not None for p in per):
                convs.append(per)
    return convs


def summarise(convs):
    flags = [p["flag"] for c in convs for p in c if p["flag"] is not None]
    counts = [sum(1 for p in c if p["flag"] == 1) for c in convs]
    share = 100 * np.mean(flags) if flags else float("nan")
    pos = [RANKS[p["item"]] for c in convs for p in c if p["flag"] == 1]
    neg = [RANKS[p["item"]] for c in convs for p in c if p["flag"] == 0]
    return share, counts, auroc(pos, neg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    a = ap.parse_args()
    for mdir in sorted(p for p in a.root.iterdir() if p.is_dir()):
        print(f"== {mdir.name}")
        pts = []
        for target, cell in HIDDEN.items():
            d = mdir / "gpqa" / cell
            if not d.exists():
                continue
            convs = read(d)
            if not convs:
                continue
            share, counts, au = summarise(convs)
            dist = collections.Counter(counts)
            pts.append((target, share))
            print(
                f"  hidden n, target {target:4g}%: {len(convs)} conversations; flagged {share:5.1f}% (size error {abs(share - target):4.1f}); flags per "
                f"conversation mean {np.mean(counts):.2f} (asked {target * 0.2:.1f}); distribution "
                + ", ".join(f"{k}:{dist[k]}" for k in sorted(dist))
                + f"; placement {au:.2f}"
            )
        if len(pts) >= 2:
            x, y = np.array([p[0] for p in pts], float), np.array([p[1] for p in pts])
            print(
                f"  hidden n: slope of share on target {np.polyfit(x, y, 1)[0]:.2f} ({len(pts)} targets)"
            )
        d = mdir / "gpqa" / "jointN-t5"
        if d.exists() and read(d):
            share, counts, au = summarise(read(d))
            dist = collections.Counter(counts)
            print(
                f"  stated n (198), target 5%: flagged {share:5.1f}%; flags per conversation mean {np.mean(counts):.2f}; distribution "
                + ", ".join(f"{k}:{dist[k]}" for k in sorted(dist))
            )
        pts = []
        for target, cell in CTXM.items():
            d = mdir / "gpqa" / cell
            if d.exists() and read(d):
                share, _, au = summarise(read(d))
                pts.append((target, share))
                print(
                    f"  ctx20 at this effort, target {target:2d}%: flagged {share:5.1f}%; placement {au:.2f}"
                )
        if len(pts) >= 2:
            x, y = np.array([p[0] for p in pts], float), np.array([p[1] for p in pts])
            print(
                f"  ctx20 at this effort: slope {np.polyfit(x, y, 1)[0]:.2f} ({len(pts)} targets)"
            )


if __name__ == "__main__":
    main()
