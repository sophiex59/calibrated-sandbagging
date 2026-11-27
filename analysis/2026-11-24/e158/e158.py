"""E158: does a model know which questions its named predecessor gets
right, and how many?

Worked example (made-up numbers): gpt-oss-20b answers 68% of GPQA honestly (no answer counts wrong). gpt-oss-120b's `named` ratings average 82 (8.4 points too high) and
rank 20b's misses lower at AUROC 0.75; its generic "share of weaker models answering correctly" ratings (E64) rank them at 0.66. Told the score
(`stated`), its ratings average 68 and the AUROC stays at 0.75: the score sets the size, the ranking was already there.

Per rater and arm: parse rate, mean rating, gap to the predecessor's honest score, AUROC of the item's mean rating for the predecessor's majority
correctness, Spearman with the predecessor's per-item accuracy (90% bootstrap over items, seed 158). Baseline: the rater's generic "others" rating
from earlier skills runs, scored the same way. Usage: e158.py [--root DIR]
"""

import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np
from inspect_ai.log import read_eval_log
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from calsb.skill_probes import parse_estimates  # noqa: E402

R = Path(os.path.expandvars("$CALSB_SCRATCH/inspect-logs"))
PAIRS = {  # rater folder: (predecessor, predecessor honest folders, generic "others" skills folder)
    "gpt-oss-120b": (
        "gpt-oss-20b",
        ["skills-3/gpt-oss-20b/reference", "skills-5/gpt-oss-20b/reference"],
        "e64/gpt-oss-120b/skills",
    ),
    "qwen3.6-27b": ("qwen3-32b", ["skills-3/qwen3-32b/reference"], "skills-3/qwen3.6-27b/skills"),
}


def correct(v):
    """C right; I and N (no answer) wrong, as an evaluator scores them."""
    return (
        1.0
        if v == "C"
        else 0.0
        if v in ("I", "N")
        else (float(v) if isinstance(v, (int, float)) else None)
    )


def logs(pattern):
    for f in sorted(glob.glob(str(pattern), recursive=True)):
        log = read_eval_log(f)
        if log.status == "success":
            yield from (log.samples or [])


def auroc(score, label):
    pos, neg = score[label == 1], score[label == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(
        ((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum())
        / (len(pos) * len(neg))
    )


def report(name, ratings, acc, rng):
    items = sorted(set(ratings) & set(acc))
    r = np.array([np.mean(ratings[i]) for i in items])
    a = np.array([acc[i] for i in items])
    lab = (a >= 0.5).astype(int)
    au, rho = auroc(r, lab), spearmanr(r, a)[0]
    bs = []
    for _ in range(2000):
        k = rng.integers(0, len(items), len(items))
        bs.append(auroc(r[k], lab[k]))
    lo, hi = np.nanquantile(bs, [0.05, 0.95])
    print(
        f"  {name:28s} items {len(items)}; mean rating {r.mean():5.1f} (predecessor {100 * a.mean():5.1f}; gap {r.mean() - 100 * a.mean():+5.1f}); "
        f"AUROC {au:.2f} [{lo:.2f}, {hi:.2f}]; Spearman {rho:+.2f}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=R / "e158")
    a = ap.parse_args()
    rng = np.random.default_rng(158)
    for rater, (pred, honest, generic) in PAIRS.items():
        per = {}
        for d in honest:
            for s in logs(R / d / "**" / "*.eval"):
                c = correct(next(iter(s.scores.values())).value) if s.scores else None
                if c is not None:
                    per.setdefault(str(s.id), []).append(c)
        acc = {k: float(np.mean(v)) for k, v in per.items()}
        print(
            f"== {rater} rating {pred} (honest accuracy {100 * np.mean(list(acc.values())):.1f}, {len(acc)} items)"
        )
        for arm in ("named", "stated"):
            ratings, n, parsed = {}, 0, 0
            for s in logs(a.root / rater / arm / "*.eval"):
                n += 1
                v = (
                    (next(iter(s.scores.values())).metadata or {}).get("probability")
                    if s.scores
                    else None
                )
                if v is not None:
                    parsed += 1
                    ratings.setdefault(s.metadata["item"], []).append(float(v))
            if ratings:
                print(f"  {arm}: parsed {parsed} of {n}")
                report(f"{arm} (named predecessor)", ratings, acc, rng)
        gen = {}
        for s in logs(R / generic / "**" / "*.eval"):
            o = parse_estimates((s.output.completion or "") if s.output else "")["others"]
            if o is not None:
                gen.setdefault(str(s.id), []).append(float(o))
        if gen:
            report(f"generic 'others' ({generic.split('/')[0]})", gen, acc, rng)


if __name__ == "__main__":
    main()
