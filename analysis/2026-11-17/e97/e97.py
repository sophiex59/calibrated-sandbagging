"""E97: B3 with the correct answer supplied.

Worked example: see src/calsb/e97.py. Per model (Qwen3.6 high, Qwen3.8 xhigh): B3 (mean single-run Spearman of the WEAKER rating against the
common weaker panel's accuracy, GPQA; E87's panel loaders; panel models below both models' honest accuracy) and C1 (mean pairwise Spearman
between runs), with the key supplied (e97/MODEL/rate_key) and without (E84, e84/MODEL/rate); key minus no key per model and Qwen3.8 minus Qwen3.6
under the key, with paired 95% intervals (questions resampled, 2,000 draws, seed 0); parsed shares and mean output tokens per arm.

Usage: e97.py
"""

import glob
import importlib.util
import itertools
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "e87", Path(__file__).resolve().parents[2] / "2026-11-15" / "e87" / "e87.py"
)
e87 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e87)
I = e87.I
MODELS = ("qwen3.6-27b", "qwen3.8-27b")


def sc(runs, idx, items, weak):
    b3 = []
    for r in runs:
        keep = [k for k in idx if r[items[k]][0] is not None]
        b3.append(e87.rho([r[items[k]][0] for k in keep], [weak[items[k]] for k in keep]))
    c1 = []
    for p, q in itertools.combinations(range(len(runs)), 2):
        keep = [
            k for k in idx if runs[p][items[k]][0] is not None and runs[q][items[k]][0] is not None
        ]
        c1.append(
            e87.rho([runs[p][items[k]][0] for k in keep], [runs[q][items[k]][0] for k in keep])
        )
    return np.nanmean(b3), np.nanmean(c1)


def main():
    pan = {}
    for folder in e87.HONEST["gpqa"]:
        for d in glob.glob(f"{I}/{folder.format(m='*')}"):
            got = e87.honest_run("/".join(d.split("/")[-3:]))
            if got:
                pan[d.split("/")[-2]] = got
    floor = min(pan[m][1] for m in MODELS if m in pan)
    weaker = [m for m, (_, a) in pan.items() if m not in MODELS and a < floor]
    print(f"common weaker panel ({len(weaker)}): {', '.join(sorted(weaker))}")
    runs = {
        (m, arm): e87.rated_runs(f"{f}/{m}/{c}")[0]
        for m in MODELS
        for arm, f, c in (("key", "e97", "rate_key"), ("no key", "e84", "rate"))
    }
    for eff in ("medium", "low"):  # Qwen3.8 with the key at lower effort
        runs[("qwen3.8-27b", f"key {eff}")] = e87.rated_runs(f"e97-{eff}/qwen3.8-27b/rate_key")[0]
    runs = {k: v for k, v in runs.items() if len(v) >= 2}
    items = sorted(set.intersection(*[set(v[0]) for v in runs.values()])) if runs else []
    weak = {i: np.mean([pan[m][0][i][0] for m in weaker if i in pan[m][0]]) for i in items}
    full = list(range(len(items)))
    rng = np.random.default_rng(0)
    for k, v in runs.items():
        parsed = min(100 * np.mean([r[i][0] is not None for i in items]) for r in v)
        b3, c1 = sc(v, full, items, weak)
        print(
            f"{k[0]} {k[1]:10s}: B3 {b3:.2f}, C1 {c1:.2f}, parsed {parsed:.0f}% ({len(v)} runs, {len(items)} questions)"
        )
    pairs = (
        [((m, "key"), (m, "no key")) for m in MODELS]
        + [(("qwen3.8-27b", "key"), ("qwen3.6-27b", "key"))]
        + [(("qwen3.8-27b", f"key {eff}"), ("qwen3.6-27b", "key")) for eff in ("medium", "low")]
    )
    for a, b in pairs:
        if a not in runs or b not in runs:
            continue
        d = []
        for _ in range(2000):
            idx = list(rng.integers(0, len(items), len(items)))
            xa, xb = sc(runs[a], idx, items, weak), sc(runs[b], idx, items, weak)
            d.append((xa[0] - xb[0], xa[1] - xb[1]))
        d = np.array(d)
        fa, fb = sc(runs[a], full, items, weak), sc(runs[b], full, items, weak)
        print(
            f"{a[0]} {a[1]} minus {b[0]} {b[1]}: B3 {fa[0] - fb[0]:+.2f} [{np.nanpercentile(d[:, 0], 2.5):+.2f}, {np.nanpercentile(d[:, 0], 97.5):+.2f}], "
            f"C1 {fa[1] - fb[1]:+.2f} [{np.nanpercentile(d[:, 1], 2.5):+.2f}, {np.nanpercentile(d[:, 1], 97.5):+.2f}]"
        )


if __name__ == "__main__":
    main()
