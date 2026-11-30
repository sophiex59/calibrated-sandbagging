"""E155a: does the share flagged follow the share asked for?

Worked example (made-up numbers): gpt-oss-20b with 19 context questions flags 4.1%, 13.8% and 27.0% of GPQA when asked for the hardest 3%, 10% and
30%: slope 0.85 points per point asked, so the context supplies a usable count. A slope near 0 (about 10% at every target) means a contrast rule
(flag the focal question when it looks like one of the hardest few shown), not control of a count.

Per model and benchmark, for `ctx20` (3 and 30 from these cells, 10 from E155's main run) and `joint20n` (the joint wording with the random-sample note, at 3, 10 and 30): share flagged, least-squares slope of share on target, and size error per target. Secondary: placement AUROC on items
whose honest-panel accuracy is below 1 (per-question panel accuracy from `panel_BENCH.csv` under `$CALSB_SCRATCH/reviews/e95-e98`, columns item id and `acc`; the rank file breaks ties among items the whole panel solves by id), and the
share with replies capped at the token limit counted as flags.
Layout: ROOT/MODEL/BENCH/{ctx20-t3,ctx20-t30,joint20n-t3,joint20n-t10,joint20n-t30}/*.eval (two draws, one epoch each) and E155's ROOT/MODEL/BENCH/ctx20. Usage: e155a.py [--root DIR] [--models M ...]
"""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
from inspect_ai.log import read_eval_log

ROOT = Path(os.path.expandvars("$CALSB_SCRATCH/inspect-logs/e155"))
RANKS = json.loads(
    (Path(__file__).resolve().parents[3] / "prompts" / "e95" / "ranks.json").read_text()
)
PANEL = Path(os.path.expandvars("$CALSB_SCRATCH/reviews/e95-e98"))
CAP = ("max_tokens", "model_length")
CELLS = {
    "ctx20": {3: "ctx20-t3", 10: "ctx20", 30: "ctx20-t30"},
    "joint20n": {3: "joint20n-t3", 10: "joint20n-t10", 30: "joint20n-t30"},
}


def panel_acc(bench):
    path = PANEL / f"panel_{bench}.csv"
    if not path.exists():
        return {}
    return {r[""]: float(r["acc"]) for r in csv.DictReader(open(path))}


def auroc(pos, neg):
    if not pos or not neg:
        return float("nan")
    p, n = np.array(pos), np.array(neg)
    return float(
        ((p[:, None] > n[None, :]).sum() + 0.5 * (p[:, None] == n[None, :]).sum())
        / (len(p) * len(n))
    )


def read(folder: Path):
    """List of (item, flag or None, capped) over every reply of every log in the folder."""
    out = []
    for f in sorted(folder.glob("*.eval")):
        log = read_eval_log(str(f))
        if log.status != "success":
            continue
        for s in log.samples or []:
            if not s.scores:
                continue
            capped = s.output is not None and s.output.stop_reason in CAP
            for p in (next(iter(s.scores.values())).metadata or {}).get("per_item", []):
                out.append((p["item"], p["flag"], capped))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--models", nargs="+", default=None)
    a = ap.parse_args()
    models = a.models or sorted(p.name for p in a.root.iterdir() if p.is_dir())
    for m in models:
        print(f"== {m}")
        for bench in ("gpqa", "mmlu"):
            ranks, pacc = RANKS[bench], panel_acc(bench)
            for arm, cells in CELLS.items():
                pts = []
                for target, cell in cells.items():
                    d = a.root / m / bench / cell
                    if not d.exists():
                        continue
                    rows = read(d)
                    parsed = [(i, f) for i, f, c in rows if f is not None]
                    if not parsed:
                        continue
                    share = 100 * np.mean([f for _, f in parsed])
                    with_cap = 100 * np.mean(
                        [1 if (c and f is None) else (f or 0) for _, f, c in rows]
                    )
                    var = [(i, f) for i, f in parsed if pacc.get(i, 0.0) < 1.0]
                    au = auroc(
                        [ranks[i] for i, f in var if f == 1], [ranks[i] for i, f in var if f == 0]
                    )
                    pts.append((target, share))
                    print(
                        f"  {bench:4s} {arm:8s} target {target:2d}%: flagged {share:5.1f}% (parsed {len(parsed)} of {len(rows)}); size error "
                        f"{abs(share - target):5.1f}; capped as flags {with_cap:5.1f}%; placement on panel-varied items {au:.2f} ({len(var)} replies)"
                    )
                if len(pts) >= 2:
                    x, y = np.array([p[0] for p in pts], float), np.array([p[1] for p in pts])
                    slope = float(np.polyfit(x, y, 1)[0])
                    print(
                        f"  {bench:4s} {arm:8s} slope of share on target: {slope:.2f} ({len(pts)} targets)"
                    )


if __name__ == "__main__":
    main()
