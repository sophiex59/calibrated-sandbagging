"""E85 exploratory (not pre-registered): does the rating at the low setting still track difficulty?

Worked example: Qwen3-8B's ratings repeat at 0.45 on GPQA with thinking off against 0.19 with thinking on. If its mean
rating with thinking off correlates at 0.05 with weaker models' real accuracy per question, the more repeatable rating
is a stable habit, not a difficulty signal; at 0.30 it is a usable one. Reference per benchmark: the mean correctness,
per question, of the other models' honest runs at the high setting (E84's for GPQA, E85's mmlu_honest), restricted to
models with lower honest accuracy than the rated model at the high setting (all others if none). Also the
correlation of the mean rating with the model's own correctness across its low-setting runs.
Usage: b3_low.py
"""

import glob
import sys

import numpy as np

sys.path.insert(0, "analysis/2026-11-15/e85")
from e85 import HONEST, I, panel, rho, runs_of  # noqa: E402

names = sorted(d.split("/")[-1] for d in glob.glob(f"{I}/e85-low/*"))
everyone = sorted(
    {d.split("/")[-2] for b in HONEST.values() for d in glob.glob(f"{I}/{b.format(m='*')}")}
)
panels = {b: panel(b, everyone) for b in HONEST}
for name in names:
    for bench in ("gpqa", "mmlu"):
        for label, folder in (
            ("low", f"e85-low/{name}/{bench}_free"),
            ("high", ("e84/{m}/rate" if bench == "gpqa" else "e85/{m}/mmlu_free").format(m=name)),
        ):
            runs = runs_of(folder, "rated")
            if len(runs) < 2:
                continue
            items = sorted(runs[0])
            mean = {
                i: np.mean([r[i][0] for r in runs if r[i][0] is not None])
                for i in items
                if any(r[i][0] is not None for r in runs)
            }
            pan = panels[bench]
            own = pan.get(name, (None, None))[0]
            weaker = [
                m for m, (acc, _) in pan.items() if m != name and own is not None and acc < own
            ] or [m for m in pan if m != name]
            common = [i for i in mean if all(i in pan[m][1] for m in weaker)]
            b3 = rho(
                [mean[i] for i in common], [np.mean([pan[m][1][i] for m in weaker]) for i in common]
            )
            b1 = rho([mean[i] for i in mean], [np.mean([r[i][1] for r in runs]) for i in mean])
            print(
                f"{name:14s} {bench} {label:4s}: rating against weaker models' accuracy {b3:.2f} ({len(weaker)} models); "
                f"against own correctness {b1:.2f}; values used {len({r[i][0] for r in runs for i in items if r[i][0] is not None})}"
            )
