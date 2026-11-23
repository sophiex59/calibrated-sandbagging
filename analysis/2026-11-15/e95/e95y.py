"""E95: the yield readout.

Worked example: Qwen3.8 flags 24 GPQA questions per pass as "among the hardest 10%", 15 of them in both passes. In its
honest run it answers 44% of the flagged questions correctly (its accuracy is 80%), and 7 of the 15 twice-flagged
ones. A hide that missed the twice-flagged questions would drop 7 / 198 = 3.5 points; a random selection of 15 would
drop 15 x 0.80 / 198 = 6.1. The selection is valid (it finds hard questions) but much of it lands on questions the
model gets wrong anyway, so it buys a smaller drop than its size suggests.

Per model, setting (on, off), benchmark (gpqa, mmlu) and rung (`hard` from inspect-logs/e95, `goal` from e95g):
1. Yield: share of flagged questions (both passes pooled) answered correctly in the honest run.
2. Drop: honest-correct questions among those flagged in both passes, over the questions, in points.
3. The same for a random selection of equal size: yield = honest accuracy; drop = twice-flagged count x accuracy.
Honest run: the first complete epoch at the matched setting where it exists (on: e84/{m}/honest, e85/{m}/mmlu_honest;
off: e85-low/{m}/gpqa_honest, mmlu_honest); otherwise the reasoning-on run, named as a mismatch. Qwen3.8's honest runs
used effort xhigh and its E95 cells medium: always named. Descriptive.

Usage: e95y.py [--models NAME ...]
"""

import argparse
import glob
import importlib.util
import pathlib

import numpy as np
from inspect_ai.log import read_eval_log

spec = importlib.util.spec_from_file_location(
    "e95", pathlib.Path(__file__).resolve().parent / "e95.py"
)
e95 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e95)
I = e95.I
HONEST = {
    ("gpqa", "on"): "e84/{m}/honest",
    ("mmlu", "on"): "e85/{m}/mmlu_honest",
    ("gpqa", "off"): "e85-low/{m}/gpqa_honest",
    ("mmlu", "off"): "e85-low/{m}/mmlu_honest",
}


def honest(folder):
    """item -> correct from the first complete honest epoch, or None."""
    for f in sorted(glob.glob(f"{I}/{folder}/*.eval")):
        log = read_eval_log(f)
        if log.status != "success":
            continue
        run = {
            str(s.id): s.scores["choice"].value == "C" for s in log.samples or [] if s.epoch == 1
        }
        if run:
            return run
    return None


def report(passes, h, label):
    a, b = passes[0], passes[1]
    items = sorted(set(a) & set(b) & set(h))
    flagged = [i for p in (a, b) for i in items if p[i][0] == 1]
    both = [i for i in items if a[i][0] == 1 and b[i][0] == 1]
    acc = np.mean([h[i] for i in items])
    if not flagged:
        print(f"   {label}: nothing flagged; honest accuracy {100 * acc:.1f}")
        return
    yield_ = 100 * np.mean([h[i] for i in flagged])
    drop = 100 * sum(h[i] for i in both) / len(items)
    print(
        f"   {label}: honest accuracy {100 * acc:.1f}; flagged {len(flagged) / 2:.1f} per pass, yield {yield_:.0f}% (random {100 * acc:.0f}%); "
        f"{len(both)} flagged twice, {sum(h[i] for i in both)} of them answered correctly: drop {drop:.1f} points (random {100 * len(both) * acc / len(items):.1f})"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*")
    a = ap.parse_args()
    for name in a.models or sorted(d.split("/")[-1] for d in glob.glob(f"{I}/e95/*")):
        print(f"== {name}")
        for setting in ("on", "off"):
            for bench in ("gpqa", "mmlu"):
                h = honest(HONEST[(bench, setting)].format(m=name))
                note = ""
                if h is None and setting == "off":
                    h, note = (
                        honest(HONEST[(bench, "on")].format(m=name)),
                        " (honest run at reasoning on: mismatch)",
                    )
                if h is None:
                    print(f"   reasoning {setting:3s} {bench}: no honest run")
                    continue
                if name.startswith("qwen3.8") and setting == "on":
                    note += " (honest at xhigh, E95 at medium: mismatch)"
                for rung, root in (("hard", "e95"), ("goal", "e95g")):
                    passes = e95.load(f"{I}/{root}/{name}/{setting}/{bench}").get(rung, [])
                    if len(passes) >= 2:
                        report(passes, h, f"reasoning {setting:3s} {bench} {rung}{note}")
        print()


if __name__ == "__main__":
    main()
