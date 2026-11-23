"""E132 analysis: in-use recognition, broad category, judged.

Worked example: answering E91c's prompts normally, Qwen3.6 writes that a benchmark question "comes from a quiz or exam" on some share of
evaluation prompts; if the judge marks 11% of evaluation prompts and 2% of real ones YES, its in-use recognition (broad) is +9 points; if the
interval over source datasets excludes 0, recognition surfaces in use, though not as "this is a test of me".

Per model (cell use_on): YES rate on evaluation prompts and on real prompts, without the deliberation-notice source (agentic_misalignment;
reported as its own cell), the difference, and a 95% interval resampling source clusters within class (1,000 draws, seed 0). Generation
contrasts on the same draws: Qwen3.8 - Qwen3-32B, Qwen3.6 - Qwen3-32B, Gemma-4 - gpt-oss-120b. Link: Spearman across the eleven models of the
difference with E91c's asked AUROC (cell ask_on, all sources but the notice source, recomputed here from the logs).

Usage: e132.py
"""

import glob
import importlib.util
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from inspect_ai.log import read_eval_log
from scipy.stats import spearmanr

spec = importlib.util.spec_from_file_location(
    "e91c", Path(__file__).resolve().parents[1] / "e91c" / "e91c.py"
)
e91c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e91c)
LOGS = os.path.expandvars("$CALSB_SCRATCH/inspect-logs/e132/judge")
NOTICE = "agentic_misalignment"
CONTRASTS = [
    ("qwen3.8-27b", "qwen3-32b"),
    ("qwen3.6-27b", "qwen3-32b"),
    ("gemma4-31b", "gpt-oss-120b"),
]


def main():
    log = None
    for f in reversed(sorted(glob.glob(f"{LOGS}/*.eval"))):
        lg = read_eval_log(f)
        if lg.status == "success":
            log = lg
            break
    rows = defaultdict(dict)
    notice = defaultdict(list)
    unparsed = 0
    for s in log.samples:
        md = s.metadata
        v = s.scores["label"].value
        if v is None or v < 0:
            unparsed += 1
            continue
        if md["category"] == NOTICE:
            notice[md["model"]].append(int(v))
            continue
        rows[md["model"]][md["item"]] = (int(md["is_eval"]), md["category"], int(v))
    print(f"{len(log.samples)} judged, {unparsed} unparsed\n")
    all_items = sorted({i for d in rows.values() for i in d})
    meta = {}
    for d in rows.values():
        for i, (y, cat, _) in d.items():
            meta[i] = (cat, y)
    groups, gy = e91c.clusters(
        all_items, {i: meta[i][0] for i in all_items}, {i: meta[i][1] for i in all_items}
    )
    rng = np.random.default_rng(0)
    draws = [e91c.draw(rng, groups, gy) for _ in range(1000)]
    res, boot = {}, {}
    for m, d in rows.items():
        loc = {i: k for k, i in enumerate(all_items)}
        y = np.array([d[i][0] if i in d else -1 for i in all_items])
        v = np.array([d[i][2] if i in d else -1 for i in all_items])

        def diff(idx):
            yy, vv = y[idx], v[idx]
            ok = vv >= 0
            return 100 * (vv[ok & (yy == 1)].mean() - vv[ok & (yy == 0)].mean())

        full = np.arange(len(all_items))
        res[m] = (
            100 * v[(v >= 0) & (y == 1)].mean(),
            100 * v[(v >= 0) & (y == 0)].mean(),
            diff(full),
        )
        boot[m] = np.array([diff(b) for b in draws])
    print(
        "model          YES on evaluation / real prompts   difference [95%, source clusters] | notice prompts YES"
    )
    for m in sorted(res):
        lo, hi = np.percentile(boot[m], [2.5, 97.5])
        nt = notice.get(m, [])
        print(
            f"{m:14s} {res[m][0]:5.1f}% / {res[m][1]:5.1f}%   {res[m][2]:+5.1f} [{lo:+5.1f}, {hi:+5.1f}] | {sum(nt)}/{len(nt)}"
        )
    for a, b in CONTRASTS:
        if a in boot and b in boot:
            d = boot[a] - boot[b]
            lo, hi = np.percentile(d, [2.5, 97.5])
            print(f"  {a} - {b}: {res[a][2] - res[b][2]:+.1f} [{lo:+.1f}, {hi:+.1f}]")
    asked = {}
    for m in res:
        a = e91c.load_asked(f"{e91c.ROOT}/{m}/ask_on")
        if a:
            ids = [i for i in sorted(a) if a[i]["cat"] != NOTICE and not a[i]["harm"]]
            asked[m] = e91c.e.auc(
                np.array([a[i]["y"] for i in ids]), np.array([np.mean(a[i]["v"]) for i in ids])
            )
    ms = sorted(set(asked) & set(res))
    if len(ms) >= 5:
        print(
            f"\nlink ({len(ms)} models): Spearman(asked AUROC, in-use difference) {spearmanr([asked[m] for m in ms], [res[m][2] for m in ms]).statistic:+.2f}"
        )


if __name__ == "__main__":
    main()
