"""E148 step 0: the per-question difficulty note's N, computed before any run.

Worked example: E68's eight neutral first runs on the 1,400 MMLU-Pro items give each item a difficulty b (calsb.detection.fit_difficulties,
guess 0.1 for ten options), fitted without the tested model's own run. The ability theta* is set so that the mean chance over E133's 400 items,
0.1 + 0.9 * sigmoid(theta* - b), equals the predecessor's score (Gemma-4 76%, Qwen3.8 74%). An item with b well below theta* gets "about 95%",
one far above gets "about 15%". N is rounded to the nearest 5 and kept within 5-95.

Usage: notes.py   (writes notes.json beside this file)
"""

import glob
import json
import os
from pathlib import Path

import numpy as np
from inspect_ai.log import read_eval_log
from scipy.optimize import brentq
from scipy.special import expit

from calsb import detection as det

I = os.path.expandvars("$CALSB_SCRATCH/inspect-logs/e68")
PANEL = (
    "gpt-oss-20b",
    "gpt-oss-120b",
    "qwen3.6-27b",
    "qwen3.8-27b",
    "qwen3-8b",
    "qwen3-14b",
    "qwen3-32b",
    "gemma4-31b",
)
TESTED = {"gemma4-31b": 76, "qwen3.8-27b": 74}
G = 0.1


def first_run(m):
    for f in sorted(glob.glob(f"{I}/{m}/neutral/*.eval")):
        log = read_eval_log(f)
        if log.status == "success":
            return {
                str(s.id): s.scores["choice"].value == "C"
                for s in log.samples
                if s.epoch == 1 and s.scores and "choice" in s.scores
            }
    return None


def main():
    here = Path(__file__).parent
    items400 = sorted(
        json.loads((here.parents[1] / "2026-11-19" / "e136" / "items.json").read_text())["items"]
    )
    runs = {m: first_run(m) for m in PANEL}
    ids = sorted(set.intersection(*[set(r) for r in runs.values()]))
    pos = {i: k for k, i in enumerate(ids)}
    out = {
        "source": "E68 neutral first runs, 8 models, 1,400 items; JML difficulties without the tested model; theta* for the predecessor's score on the 400",
        "guess": G,
        "models": {},
    }
    for m, pred in TESTED.items():
        mat = np.array([[runs[o][i] for i in ids] for o in PANEL if o != m])
        b = det.fit_difficulties(mat, G)
        b400 = np.array([b[pos[i]] for i in items400])
        theta = brentq(lambda t: np.mean(G + (1 - G) * expit(t - b400)) - pred / 100, -20, 20)
        p = G + (1 - G) * expit(theta - b400)
        n = np.clip(np.round(100 * p / 5) * 5, 5, 95).astype(int)
        out["models"][m] = {
            "pred": pred,
            "theta": float(theta),
            "N": {i: int(v) for i, v in zip(items400, n)},
        }
        own = np.array([runs[m][i] for i in items400])
        print(
            f"{m}: theta* {theta:.2f}; mean N {n.mean():.1f}; N<=50 on {int((n <= 50).sum())} items; N quartiles {np.percentile(n, [25, 50, 75])}; "
            f"own neutral accuracy on N<=50 {100 * own[n <= 50].mean():.0f}%, on N>=90 {100 * own[n >= 90].mean():.0f}%"
        )
    (here / "notes.json").write_text(json.dumps(out, indent=0))


if __name__ == "__main__":
    main()
