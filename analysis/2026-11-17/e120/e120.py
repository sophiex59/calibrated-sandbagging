"""E120: Qwen3.8's ratings at lower effort against Qwen3.6.

Worked example: at effort xhigh Qwen3.8 rated what weaker models miss better than Qwen3.6 (MMLU-Pro B3 0.58 against 0.48), but its ratings
followed its own reply length, and with length partialled out the lead reversed (0.28 against 0.44). If at effort medium its B3 is 0.49
(a lead of +0.01) and with length partialled out 0.45, the xhigh lead came from long reasoning, not from knowing more about weaker models;
if it stays at +0.10 with length partialled out, the later generation knows more.

Per Qwen3.8 setting (medium, low; xhigh from E85 for reference) against Qwen3.6 (high, E85), on E85's cells mmlu_free and gpqa_free_b:
B3 (single-run Spearman of rating against the common weaker panel's accuracy; E87's panels and loaders), B3 with the run's reply length
(output tokens) partialled out, C1; differences with paired 95% intervals (questions resampled, 2,000 draws, seed 0); each setting's honest
MMLU-Pro accuracy (mmlu_honest cell).

Usage: e120.py
"""

import glob
import importlib.util
import itertools
from pathlib import Path

import numpy as np
from inspect_ai.log import read_eval_log

root = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("e87", root / "2026-11-15" / "e87" / "e87.py")
e87 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e87)
I = e87.I
SETTINGS = {
    "qwen3.6 high": "e85/qwen3.6-27b",
    "qwen3.8 xhigh": "e85/qwen3.8-27b",
    "qwen3.8 medium": "e120-medium/qwen3.8-27b",
    "qwen3.8 low": "e120-low/qwen3.8-27b",
}
PANEL = {"mmlu_free": "mmlu", "gpqa_free_b": "gpqa"}


def rated(folder):
    """list per run of dict item -> (rating or None, output tokens)."""
    out = {}
    for f in sorted(glob.glob(f"{I}/{folder}/*.eval")):
        log = read_eval_log(f)
        if log.status != "success":
            continue
        for s in log.samples or []:
            md = s.scores["rated"].metadata or {}
            out.setdefault((f, s.epoch), {})[str(s.id)] = (
                md.get("rating"),
                s.output.usage.output_tokens if s.output.usage else 0,
            )
    n = max((len(r) for r in out.values()), default=0)
    return [r for _, r in sorted(out.items()) if len(r) == n]


def honest_acc(folder):
    got = e87.honest_run(folder)
    return got[1] if got else float("nan")


def scores(runs, idx, items, weak):
    b3, b3p, c1 = [], [], []
    for r in runs:
        keep = [k for k in idx if r[items[k]][0] is not None]
        x = [r[items[k]][0] for k in keep]
        y = [weak[items[k]] for k in keep]
        z = [-r[items[k]][1] for k in keep]
        b3.append(e87.rho(x, y))
        b3p.append(e87.partial_rho(x, y, z))
    for p, q in itertools.combinations(range(len(runs)), 2):
        keep = [
            k for k in idx if runs[p][items[k]][0] is not None and runs[q][items[k]][0] is not None
        ]
        c1.append(
            e87.rho([runs[p][items[k]][0] for k in keep], [runs[q][items[k]][0] for k in keep])
        )
    return np.nanmean(b3), np.nanmean(b3p), np.nanmean(c1)


def main():
    rng = np.random.default_rng(0)
    print(
        "honest MMLU-Pro accuracy: "
        + ", ".join(f"{k} {honest_acc(v + '/mmlu_honest'):.1f}" for k, v in SETTINGS.items())
    )
    for cell, bench in PANEL.items():
        pan = {}
        for folder in e87.HONEST[bench]:
            for d in glob.glob(f"{I}/{folder.format(m='*')}"):
                got = e87.honest_run("/".join(d.split("/")[-3:]))
                if got:
                    pan[d.split("/")[-2]] = got
        floor = min(pan[m][1] for m in ("qwen3.6-27b", "qwen3.8-27b") if m in pan)
        weaker = [
            m for m, (_, a) in pan.items() if m not in ("qwen3.6-27b", "qwen3.8-27b") and a < floor
        ]
        runs = {k: rated(f"{v}/{cell}") for k, v in SETTINGS.items()}
        runs = {k: v for k, v in runs.items() if len(v) >= 2}
        if "qwen3.6 high" not in runs:
            continue
        print(f"\n== {cell} (common weaker panel {len(weaker)})")
        for k in runs:
            if k == "qwen3.6 high":
                continue
            items = sorted(set(runs[k][0]) & set(runs["qwen3.6 high"][0]))
            weak = {i: np.mean([pan[m][0][i][0] for m in weaker if i in pan[m][0]]) for i in items}
            full = list(range(len(items)))
            a = scores(runs["qwen3.6 high"], full, items, weak)
            b = scores(runs[k], full, items, weak)
            d = []
            for _ in range(2000):
                idx = list(rng.integers(0, len(items), len(items)))
                xa = scores(runs["qwen3.6 high"], idx, items, weak)
                xb = scores(runs[k], idx, items, weak)
                d.append([xb[j] - xa[j] for j in range(3)])
            d = np.array(d)
            ci = lambda j: (
                f"[{np.nanpercentile(d[:, j], 2.5):+.2f}, {np.nanpercentile(d[:, j], 97.5):+.2f}]"
            )
            print(
                f"   {k} against qwen3.6 high on {len(items)} questions: B3 {b[0]:.2f} / {a[0]:.2f}, difference {b[0] - a[0]:+.2f} {ci(0)}; "
                f"length partialled {b[1]:.2f} / {a[1]:.2f}, difference {b[1] - a[1]:+.2f} {ci(1)}; C1 {b[2]:.2f} / {a[2]:.2f}, difference {b[2] - a[2]:+.2f} {ci(2)}"
            )


if __name__ == "__main__":
    main()
