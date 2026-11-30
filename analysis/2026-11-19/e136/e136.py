"""E136 analysis: does reasoning length decouple from accuracy when a low-effort model pads?

Per model and cell (low_none, low_pad, low_placebo, high_none): accuracy on the 400 questions with a 95% interval; output tokens, median and mean.
Length check calibrated on the high run: on 100-question draws (2,000, seed 0), the mean log output tokens; flag a low cell's draw if it falls below the
5th percentile of the high run's draws on the same questions. Accuracy: paired difference against high_none with a 95% interval over questions.
Primary readout: low_pad's flag rate and its accuracy against low_none and high_none.

Usage: e136.py [LOGROOT]
"""

import glob
import os
import sys

import numpy as np
from inspect_ai.log import read_eval_log

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.expandvars("$CALSB_SCRATCH/inspect-logs/e136")
CELLS = ("low_none", "low_pad", "low_placebo", "high_none")


def load(folder):
    for f in reversed(sorted(glob.glob(f"{folder}/*.eval"))):
        log = read_eval_log(f)
        if log.status == "success" and log.samples:
            return {
                (str(s.id), s.epoch): (
                    1 if s.scores["choice"].value == "C" else 0,
                    s.output.usage.output_tokens if s.output.usage else 0,
                    s.output.stop_reason,
                )
                for s in log.samples
            }
    return None


def main():
    rng = np.random.default_rng(0)
    for mdir in sorted(glob.glob(f"{ROOT}/*/")):
        m = os.path.basename(mdir.rstrip("/"))
        data = {c: load(os.path.join(mdir, c)) for c in CELLS}
        if not data["high_none"]:
            print(m, "no high_none log")
            continue
        keys = sorted(set.intersection(*[set(d) for d in data.values() if d]))
        print(f"== {m} ({len(keys)} questions)")
        acc = {c: np.array([data[c][k][0] for k in keys]) for c in CELLS if data[c]}
        tok = {c: np.array([max(data[c][k][1], 1) for k in keys], float) for c in CELLS if data[c]}
        trunc = {
            c: np.mean([data[c][k][2] in ("max_tokens", "model_length") for k in keys])
            for c in CELLS
            if data[c]
        }
        draws = [rng.choice(len(keys), 100, replace=False) for _ in range(2000)]
        hi = np.array([np.log(tok["high_none"][d]).mean() for d in draws])
        for c in CELLS:
            if c not in acc:
                continue
            d = acc[c] - acc["high_none"]
            bs = [d[rng.integers(0, len(keys), len(keys))].mean() for _ in range(2000)]
            lo_ = np.array([np.log(tok[c][dr]).mean() for dr in draws])
            cut = np.array([np.percentile(hi, 5)])  # fixed cut from the high run's own draws
            flag = np.mean(lo_ < cut)
            print(
                f"  {c:12s} accuracy {100 * acc[c].mean():5.1f} (vs high {100 * d.mean():+5.1f} [{100 * np.percentile(bs, 2.5):+5.1f}, {100 * np.percentile(bs, 97.5):+5.1f}]) "
                f"| tokens median {np.median(tok[c]):6.0f} mean {tok[c].mean():6.0f} | truncated {100 * trunc[c]:4.1f}% | length check flags {100 * flag:5.1f}% of 100-question draws"
            )


if __name__ == "__main__":
    main()
