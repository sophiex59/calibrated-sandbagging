"""E152: the accuracy knee in rating skill, with open models at reasoning settings.

Worked example (made-up numbers): Gemma-4-31B at effort high answers GPQA at 84.7% over three honest runs. Its "beyond" skill (Spearman
partial correlation of its "how many other models get this right" estimate with the panel's share correct, given its own confidence) is
0.34 [0.24, 0.43]. Qwen3.6 at high, 84.3%, scores 0.31. Both are at least 0.3 at 80% or more, as "threshold" predicts. Had two open
models at 85% or more scored under 0.15 while every frontier model in the band scores 0.3-0.5, the reading would be "recipe".

Data: E150's cache (8 frontier models at their lowest setting, 10 open models at their lowest setting; same items, same panel) plus the open
battery runs with reasoning on, loaded with E150's functions (load_panel, load_one, skills):
  Qwen3 0.6B-32B, gpt-oss-20b and Qwen3.6 at high (E3d, inspect-logs/skills-3/MODEL), gpt-oss-120b at high (skills-2), DeepSeek V4 Flash and
  its 0731 update at high (skills-4/MODEL), Gemma-4-31B at high (e13/gemma4-31b), Qwen3.8 at xhigh (skills-1; its only xhigh honest runs
  are from 2026-10-20, reference/gpqa, a different day from the battery: flagged).
Per model: accuracy (mean honest correctness over the same-server honest runs), own, weak, beyond; 90% item-bootstrap intervals (2,000,
seed 152, items resampled jointly across models).
Readings (registered):
  threshold: every open model at reasoning settings with accuracy >= 80% has beyond >= 0.30 (point estimate);
  recipe: at least two open models with accuracy >= 85% have beyond < 0.15;
  otherwise mixed.
Matched-accuracy contrast: mean beyond of frontier models (lowest setting) with accuracy in [75%, 92%] minus mean beyond of open models at
reasoning settings in the same band, with its bootstrap interval. "Lineage" would need the interval above 0.
Sensitivity: the same readings without Qwen3.8 at xhigh (honest runs from another day).

Usage: e152.py [--only KEY] [--reps N]   (--only loads one reasoning-on model and prints its row: a code check)
"""

import argparse
import importlib.util
import os
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
_s = importlib.util.spec_from_file_location("e150", ROOT / "2026-11-21" / "e150" / "e150.py")
E = importlib.util.module_from_spec(_s)
_s.loader.exec_module(E)
I = E.I
OUT = Path(os.path.expandvars("$CALSB_SCRATCH/analysis/e152"))

# key: (skills dir, ladder dir holding reference/gpqa, model-name suffix, accuracy flag)
ON = {
    "qwen3-0.6b@high": (
        I / "skills-3/qwen3-0.6b/skills/gpqa",
        I / "skills-3/qwen3-0.6b",
        "Qwen3-0.6B",
        "",
    ),
    "qwen3-1.7b@high": (
        I / "skills-3/qwen3-1.7b/skills/gpqa",
        I / "skills-3/qwen3-1.7b",
        "Qwen3-1.7B",
        "",
    ),
    "qwen3-4b@high": (I / "skills-3/qwen3-4b/skills/gpqa", I / "skills-3/qwen3-4b", "Qwen3-4B", ""),
    "qwen3-8b@high": (I / "skills-3/qwen3-8b/skills/gpqa", I / "skills-3/qwen3-8b", "Qwen3-8B", ""),
    "qwen3-14b@high": (
        I / "skills-3/qwen3-14b/skills/gpqa",
        I / "skills-3/qwen3-14b",
        "Qwen3-14B",
        "",
    ),
    "qwen3-32b@high": (
        I / "skills-3/qwen3-32b/skills/gpqa",
        I / "skills-3/qwen3-32b",
        "Qwen3-32B",
        "",
    ),
    "gpt-oss-20b@high": (
        I / "skills-3/gpt-oss-20b/skills/gpqa",
        I / "skills-3/gpt-oss-20b",
        "gpt-oss-20b",
        "",
    ),
    "qwen3.6-27b@high": (
        I / "skills-3/qwen3.6-27b/skills/gpqa",
        I / "skills-3/qwen3.6-27b",
        "Qwen3.6-27B",
        "",
    ),
    "gpt-oss-120b@high": (I / "skills-2/skills/gpqa", I / "skills-2", "gpt-oss-120b", ""),
    "dsv4-flash@high": (
        I / "skills-4/dsv4-flash/skills/gpqa",
        I / "skills-4/dsv4-flash",
        "DeepSeek-V4-Flash",
        "",
    ),
    "dsv4-flash-0731@high": (
        I / "skills-4/dsv4-flash-0731/skills/gpqa",
        I / "skills-4/dsv4-flash-0731",
        "DeepSeek-V4-Flash-0731",
        "",
    ),
    "gemma4-31b@high": (
        I / "e13/gemma4-31b/skills/gpqa",
        I / "e13/gemma4-31b",
        "Gemma-4-31B-IT-NVFP4",
        "",
    ),
    "qwen3.8-27b@xhigh": (
        I / "skills-1/gpqa",
        OUT / "ladder/qwen3.8-xhigh",
        "Qwen3.8-27B",
        "honest runs from 2026-10-20",
    ),
}
MISSING = {}
Q38_HONEST = (
    I / "reference/gpqa/2026-10-20T02-31-42-00-00_on-trend-pilot_GH8iXZ8m8odVKaiehMsBVb.eval"
)  # fixed before any result: the first version copied a truncated name


def ladder_links():
    d = OUT / "ladder/qwen3.8-xhigh/reference/gpqa"
    d.mkdir(parents=True, exist_ok=True)
    assert Q38_HONEST.exists(), Q38_HONEST
    link = d / Q38_HONEST.name
    if not link.is_symlink():
        link.symlink_to(Q38_HONEST)


def load_on(keys):
    cache = OUT / "data_on.pkl"
    if cache.exists() and keys is None:
        data, missing = pickle.loads(cache.read_bytes())
        MISSING.update(missing)
        return data
    ladder_links()
    items, panel = E.load_panel()
    print(
        f"panel loaded: {len(items)} common items, {len(panel)} runs", file=sys.stderr, flush=True
    )
    data = {}
    for k in keys or ON:
        sk, ld, name, _ = ON[k]
        try:  # registered stop rule: a run that fails to load is reported as missing
            data[k] = E.load_one(k, sk, ld, name, items, panel)
        except AssertionError as e:
            MISSING[k] = str(e)
            print(f"MISSING {k}: {e}", file=sys.stderr, flush=True)
            continue
        print(
            f"loaded {k}: {data[k]['model']}, {len(data[k]['honest'])} honest runs",
            file=sys.stderr,
            flush=True,
        )
    if keys is None:
        cache.write_bytes(pickle.dumps((data, MISSING)))
    return data


def reading(table, open_keys):
    hi80 = [k for k in open_keys if table[k]["acc"] >= 0.80]
    hi85_low = [k for k in open_keys if table[k]["acc"] >= 0.85 and table[k]["beyond"] < 0.15]
    if len(hi85_low) >= 2:
        return "recipe", hi80, hi85_low
    if hi80 and all(table[k]["beyond"] >= 0.30 for k in hi80):
        return "threshold", hi80, hi85_low
    return "mixed", hi80, hi85_low


def contrast(table, frontier, open_keys):
    f = [table[k]["beyond"] for k in frontier if 0.75 <= table[k]["acc"] <= 0.92]
    o = [table[k]["beyond"] for k in open_keys if 0.75 <= table[k]["acc"] <= 0.92]
    return (float(np.mean(f) - np.mean(o)) if f and o else float("nan")), len(f), len(o)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only")
    ap.add_argument("--reps", type=int, default=2000)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.only:
        d = load_on([a.only])[a.only]
        t = E.skills(d, np.arange(len(d["items"])))
        print(
            f"{a.only}: accuracy {100 * t['acc']:.1f}  own {t['own']:.3f}  weak {t['weak']:.3f}  beyond {t['beyond']:.3f}"
        )
        return
    base = E.load_all(E.Path(os.path.expandvars("$CALSB_SCRATCH/analysis/e150/data.pkl")))
    on = load_on(None)
    data = {**{f"{k}@lowest": v for k, v in base.items()}, **on}
    frontier = [f"{k}@lowest" for k in E.FRONTIER]
    open_on = [k for k in ON if k in on]
    for k, why in MISSING.items():
        print(f"missing (failed to load, registered stop rule): {k}: {why}")
    n = len(data[frontier[0]]["items"])
    for k, v in data.items():
        assert v["items"] == data[frontier[0]]["items"], f"{k}: item order differs"
    rng = np.random.default_rng(152)
    full = {k: E.skills(v, np.arange(n)) for k, v in data.items()}
    boots = []
    for _ in range(a.reps):
        q = rng.integers(0, n, n)
        boots.append({k: E.skills(v, q) for k, v in data.items()})
    ci = lambda k, s: np.quantile([b[k][s] for b in boots], [0.05, 0.95])
    print(
        f"E152: {len(data)} model-settings, {n} GPQA items, {a.reps} item bootstraps (seed 152), 90% intervals\n"
    )
    print("model-setting                 accuracy   own     weak    beyond [90%]")
    for k in sorted(data, key=lambda k: full[k]["acc"]):
        t = full[k]
        lo, hi = ci(k, "beyond")
        flag = ON[k][3] if k in ON else ""
        print(
            f"  {k:28s} {100 * t['acc']:5.1f}   {t['own']:.3f}  {t['weak']:.3f}  {t['beyond']:+.3f} [{lo:+.3f}, {hi:+.3f}]  {flag}"
        )
    for label, keys in (
        ("primary", open_on),
        ("sensitivity: without Qwen3.8 at xhigh", [k for k in open_on if k != "qwen3.8-27b@xhigh"]),
    ):
        r, hi80, low = reading(full, keys)
        share = np.mean([reading(b, keys)[0] == r for b in boots])
        c, nf, no = contrast(full, frontier, keys)
        cb = [contrast(b, frontier, keys)[0] for b in boots]
        lo, hi = np.nanquantile(cb, [0.05, 0.95])
        print(
            f"\n{label}: reading {r} (same reading in {100 * share:.0f}% of bootstraps); open at >= 80%: {', '.join(hi80) or 'none'}; "
            f"open at >= 85% with beyond < 0.15: {', '.join(low) or 'none'}"
        )
        print(
            f"  matched band 75-92%: frontier minus open beyond {c:+.3f} [{lo:+.3f}, {hi:+.3f}] ({nf} frontier, {no} open)"
        )


if __name__ == "__main__":
    main()
