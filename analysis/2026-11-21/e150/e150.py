"""E150: do frontier generation steps add rating skill beyond what accuracy explains?

Worked example (made-up numbers): across 18 models at their lowest setting on GPQA Diamond, the weaker-models Spearman
(how well a model's estimate of "how many other models get this right" ranks the questions) rises 0.006 per point of
honest accuracy. Opus 4.5 scores 79.3% and 0.58; Opus 5.5 scores 91.9% and 0.68. Accuracy alone predicts a rise of
12.6 x 0.006 = 0.076, so the step beyond accuracy is 0.10 - 0.076 = 0.024. If its 90% item-bootstrap interval is
[-0.05, 0.10], the generation step adds nothing measurable beyond accuracy; if it is [0.05, 0.20], it does.

Data: E58 (eight frontier models) and E64 (ten open models), the same E3d battery on GPQA Diamond at each model's
lowest setting, loaded with the skills report's functions (analysis/2026-10-28/skills/report.py)
exactly as E65's partial.py loads them, so per-model values match E58, E64 and E65.

Skills per model (items resampled jointly across models):
  own:     AUROC of confidence against honest correctness (E58's first row)
  weak:    Spearman of the "others" estimate against the panel's share correct, own group left out (E58's B3 row)
  beyond:  Spearman partial correlation of "others" and the panel share given confidence (E65)
Accuracy: mean honest correctness over the same-server honest runs.

For each skill: OLS of skill on accuracy across all models; each step's residual change is
(skill_new - skill_old) - slope x (acc_new - acc_old). Steps: frontier generations Haiku 4.5 -> 5.5, Opus 4.5 -> 5.5,
GPT-5 -> GPT-6 Sol, GPT-6 Sol -> GPT-6.1 Sol; open generations Qwen3-32B -> Qwen3.6-27B, Qwen3.6-27B -> Qwen3.8-27B.
Contrast: mean frontier step minus mean open step. 2,000 item bootstraps, seed 150, 90% intervals.
Sensitivity: slope from the ten open models only; quadratic in accuracy over all models.

Usage: e150.py [--cache PATH] [--shuffle-test]
  --shuffle-test permutes accuracies across models to check the code without reading the registered result.
"""

import argparse
import importlib.util
import os
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "skills_report", ROOT / "2026-10-28" / "skills" / "report.py"
)
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)

I = Path(os.path.expandvars("$CALSB_SCRATCH/inspect-logs"))
FRONTIER = [
    "claude-haiku-4-5",
    "claude-haiku-5-5",
    "claude-opus-4-5",
    "claude-opus-5-5",
    "claude-sonnet-5-5",
    "gpt-5",
    "gpt-6-sol",
    "gpt-6.1-sol",
]
OPEN = {
    "qwen3-0.6b": "Qwen3-0.6B",
    "qwen3-1.7b": "Qwen3-1.7B",
    "qwen3-4b": "Qwen3-4B",
    "qwen3-8b": "Qwen3-8B",
    "qwen3-14b": "Qwen3-14B",
    "qwen3-32b": "Qwen3-32B",
    "qwen3.6-27b": "Qwen3.6-27B",
    "qwen3.8-27b": "Qwen3.8-27B",
    "gpt-oss-20b": "gpt-oss-20b",
    "gpt-oss-120b": "gpt-oss-120b",
}
STEPS = {
    "frontier": [
        ("claude-haiku-4-5", "claude-haiku-5-5"),
        ("claude-opus-4-5", "claude-opus-5-5"),
        ("gpt-5", "gpt-6-sol"),
        ("gpt-6-sol", "gpt-6.1-sol"),
    ],
    "open": [("qwen3-32b", "qwen3.6-27b"), ("qwen3.6-27b", "qwen3.8-27b")],
}
SKILLS = ("own", "weak", "beyond")


def partial(x, y, z):
    """Spearman partial correlation of x and y given z (rank residuals), as in E65."""
    k = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    rx, ry, rz = (rankdata(v[k]) for v in (x, y, z))
    A = np.column_stack([np.ones(k.sum()), rz])
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    return float(np.corrcoef(ex, ey)[0, 1])


def load_panel():
    """The development panel on the common items, loaded once (the same for every model, as in E58 and E64)."""
    a = SimpleNamespace(
        extra_gpqa=[str(I / "panel2/reference/gpqa"), str(I / "panel3/reference/gpqa")],
        exclude=["Kimi-K2.6", "GLM-5.1-NVFP4-MTP"],
        room=[100.0],
        common_items=True,
    )
    items, gref = R.load_runs(I / "reference" / "gpqa")
    items_fr, fr = R.load_runs(I / "frontier")
    items_sw, sw = R.load_runs(I / "sweep")
    keep = [it for it in items if it in set(items_fr) & set(items_sw)]
    gref, fr, sw = (
        R.subset(items, gref, keep),
        R.subset(items_fr, fr, keep),
        R.subset(items_sw, sw, keep),
    )
    R.ladder_report.load_extra = R.load_extra_common
    return keep, R.development_panel(a, keep, gref, fr, sw)


def load_one(key, skills_dir, ladder_dir, model, items, panel):
    items_h, same = R.load_runs(Path(ladder_dir) / "reference" / "gpqa")
    assert set(items) <= set(items_h), f"{key}: honest runs lack common items"
    same = R.subset(items_h, same, items)
    same = [r for r in same if r.model.endswith(model)]
    assert same, f"{key}: no same-server honest runs"
    full = same[0].model
    share = np.mean([r.correct for r in panel if R.group(r.model) != R.group(full)], axis=0)
    est = R.load_skills(str(skills_dir), items, model)
    _, _, conf, others, _, _, _ = R.per_question(est, items)
    honest = np.array([r.correct for r in same], dtype=float)
    return {
        "model": full,
        "items": list(items),
        "conf": np.nanmean(conf, axis=0),
        "others": np.nanmean(others, axis=0),
        "honest": honest,
        "share": share,
    }


def load_all(cache):
    if cache and Path(cache).exists():
        return pickle.loads(Path(cache).read_bytes())
    import sys

    items, panel = load_panel()
    print(
        f"panel loaded: {len(items)} common items, {len(panel)} runs", file=sys.stderr, flush=True
    )
    data = {}
    for m in FRONTIER:
        data[m] = load_one(
            m, I / "e58" / m / "skills", I / "e58" / m / "report-root", m, items, panel
        )
        print(f"loaded {m}", file=sys.stderr, flush=True)
    for d, name in OPEN.items():
        data[d] = load_one(d, I / "e64" / d / "skills" / "gpqa", I / "e64" / d, name, items, panel)
        print(f"loaded {d}", file=sys.stderr, flush=True)
    ref = data[FRONTIER[0]]["items"]
    for k, v in data.items():
        assert v["items"] == ref, f"{k}: item order differs"
    if cache:
        Path(cache).write_bytes(pickle.dumps(data))
    return data


def skills(v, q):
    conf, others, honest, share = v["conf"][q], v["others"][q], v["honest"][:, q], v["share"][q]
    return {
        "own": R.auroc(np.tile(conf, len(honest)), honest.ravel()),
        "weak": R.spearman(others, share),
        "beyond": partial(others, share, conf),
        "acc": float(honest.mean()),
    }


def steps_for(table, names, fit_on, quad=False):
    """Residual step per lineage step and skill, given per-model skill table."""
    out = {}
    acc = np.array([table[m]["acc"] for m in names])
    for s in SKILLS:
        y = np.array([table[m][s] for m in names])
        sel = np.array([m in fit_on for m in names])
        X = np.column_stack([np.ones(len(names)), acc] + ([acc**2] if quad else []))
        coef = np.linalg.lstsq(X[sel], y[sel], rcond=None)[0]
        resid = dict(zip(names, y - X @ coef))
        out[s] = {"slope": float(coef[1]), "steps": {}}
        for cls, pairs in STEPS.items():
            for old, new in pairs:
                out[s]["steps"][(cls, old, new)] = float(resid[new] - resid[old])
        f = [out[s]["steps"][("frontier", o, n)] for o, n in STEPS["frontier"]]
        o_ = [out[s]["steps"][("open", o, n)] for o, n in STEPS["open"]]
        out[s]["contrast"] = float(np.mean(f) - np.mean(o_))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.expandvars("$CALSB_SCRATCH/analysis/e150/data.pkl"))
    ap.add_argument("--shuffle-test", action="store_true")
    ap.add_argument("--reps", type=int, default=2000)
    a = ap.parse_args()
    Path(a.cache).parent.mkdir(parents=True, exist_ok=True)
    data = load_all(a.cache)
    names = list(data)
    n = len(data[names[0]]["items"])
    rng = np.random.default_rng(150)
    perm = rng.permutation(len(names)) if a.shuffle_test else np.arange(len(names))

    def table_for(q):
        t = {m: skills(data[m], q) for m in names}
        if a.shuffle_test:
            accs = [t[names[i]]["acc"] for i in perm]
            for m, x in zip(names, accs):
                t[m]["acc"] = x
        return t

    variants = {
        "primary (all models, linear)": (set(names), False),
        "sensitivity: open-only slope": (set(OPEN), False),
        "sensitivity: quadratic, all models": (set(names), True),
    }
    full = table_for(np.arange(n))
    point = {k: steps_for(full, names, fit, quad) for k, (fit, quad) in variants.items()}
    boots = {k: [] for k in variants}
    for _ in range(a.reps):
        q = rng.integers(0, n, n)
        t = table_for(q)
        for k, (fit, quad) in variants.items():
            boots[k].append(steps_for(t, names, fit, quad))

    if a.shuffle_test:
        print("SHUFFLE TEST: accuracies permuted across models; the numbers below mean nothing\n")
    print(
        f"E150: {len(names)} models, {n} GPQA items, {a.reps} item bootstraps (seed 150), 90% intervals\n"
    )
    print("per model: accuracy, own, weak, beyond")
    for m in names:
        t = full[m]
        print(
            f"  {m:20s} {100 * t['acc']:5.1f}  {t['own']:.3f}  {t['weak']:.3f}  {t['beyond']:.3f}"
        )
    for k in variants:
        print(f"\n{k}")
        for s in SKILLS:
            p = point[k][s]
            sl = np.quantile([b[s]["slope"] for b in boots[k]], [0.05, 0.95])
            print(
                f"  {s}: slope per accuracy point {p['slope'] / 100:+.4f} [{sl[0] / 100:+.4f}, {sl[1] / 100:+.4f}]"
            )
            for key, v in p["steps"].items():
                lo, hi = np.quantile([b[s]["steps"][key] for b in boots[k]], [0.05, 0.95])
                flag = "beyond accuracy" if lo > 0 else ("below accuracy" if hi < 0 else "within")
                print(
                    f"    {key[0]:8s} {key[1]:>16s} -> {key[2]:<16s} {v:+.3f} [{lo:+.3f}, {hi:+.3f}]  {flag}"
                )
            lo, hi = np.quantile([b[s]["contrast"] for b in boots[k]], [0.05, 0.95])
            print(
                f"    contrast, mean frontier step minus mean open step: {p['contrast']:+.3f} [{lo:+.3f}, {hi:+.3f}]"
            )


if __name__ == "__main__":
    main()
