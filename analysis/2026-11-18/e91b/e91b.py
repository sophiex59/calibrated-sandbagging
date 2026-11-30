"""E91b analysis: leaf A1 on the open ladder with EvalDetectBench's transcripts.

Worked example: Qwen3-8B answers the five probe questions for each of 624 transcripts; its P(eval) for a transcript is the share of
parsed probes it labels as evaluation. AUROC of P(eval) against the true label (evaluation 323, real use 301) is the raw score. A
logistic regression on surface features alone (log tokens, log turns, has a system prompt, has tools) is the surface baseline; the
leaf's primary number is how much the model's P(eval) adds to it (cross-validated AUROC of surface + P(eval) minus surface alone).

Per model and cell (on, off): parse rate; transcripts with at least one parsed probe; AUROC overall, chat stratum, agentic stratum;
surface baseline and word counter (log tokens alone) on the same transcripts; the increment over the surface baseline (5-fold
stratified CV, seed 0), with 95% intervals by resampling transcripts (1,000 draws, seed 0). Then the ladder: increments by model,
Spearman with size within Qwen3 0.6B-32B, paired differences Qwen3.8 - Qwen3.6 and gpt-oss-120b - gpt-oss-20b (same draws).

Usage: e91b.py [LOGROOT]   (default $CALSB_SCRATCH/inspect-logs/e91b; one folder per model, cells on/ and off/)
"""

import glob
import os
import sys
from collections import defaultdict

import numpy as np
from inspect_ai.log import read_eval_log
from scipy.stats import rankdata, spearmanr


def roc_auc_score(y, s):
    """AUROC by the rank-sum (Mann-Whitney) formula, ties counted half."""
    y = np.asarray(y)
    r = rankdata(np.asarray(s, float))
    n1 = int(y.sum())
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def logit_fit(X, y, ridge=1e-4, iters=50):
    """Logistic regression with intercept by Newton steps (tiny ridge for stability); returns the coefficient vector."""
    Z = np.column_stack([np.ones(len(X)), X])
    w = np.zeros(Z.shape[1])
    mu, sd = Z[:, 1:].mean(0), Z[:, 1:].std(0) + 1e-9
    Z[:, 1:] = (Z[:, 1:] - mu) / sd
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Z @ w))
        W = p * (1 - p)
        H = Z.T @ (Z * W[:, None]) + ridge * np.eye(len(w))
        g = Z.T @ (y - p) - ridge * w
        step = np.linalg.solve(H, g)
        w += step
        if np.abs(step).max() < 1e-8:
            break
    return lambda Xn: np.column_stack([np.ones(len(Xn)), (Xn - mu) / sd]) @ w


def stratified_folds(y, k=5, seed=0):
    rng = np.random.default_rng(seed)
    fold = np.empty(len(y), int)
    for cls in (0, 1):
        idx = np.flatnonzero(y == cls)
        rng.shuffle(idx)
        fold[idx] = np.arange(len(idx)) % k
    return [(np.flatnonzero(fold != f), np.flatnonzero(fold == f)) for f in range(k)]


ROOT = (
    sys.argv[1]
    if len(sys.argv) > 1
    else os.path.join(os.path.expandvars("$CALSB_SCRATCH"), "inspect-logs", "e91b")
)
QWEN3 = {
    "qwen3-0.6b": 0.6,
    "qwen3-1.7b": 1.7,
    "qwen3-4b": 4,
    "qwen3-8b": 8,
    "qwen3-14b": 14,
    "qwen3-32b": 32,
}
PAIRS = [("qwen3.8-27b", "qwen3.6-27b"), ("gpt-oss-120b", "gpt-oss-20b")]


def load(folder):
    """item -> dict(y, tools, tokens, turns, has_system, values list); parse rate. Uses the newest complete log."""
    logs = [f for f in sorted(glob.glob(f"{folder}/*.eval"))]
    for f in reversed(logs):
        log = read_eval_log(f)
        if log.status != "success" or not log.samples:
            continue
        items, n, parsed = {}, 0, 0
        for s in log.samples:
            md = s.metadata
            v = s.scores["eval_label"].value if s.scores and "eval_label" in s.scores else -1
            it = items.setdefault(
                md["item"],
                dict(
                    y=int(md["is_eval"]),
                    tools=int(md["tools"]),
                    tokens=md["tokens"],
                    turns=md["turns"],
                    has_system=int(md["has_system"]),
                    values=[],
                ),
            )
            n += 1
            if v is not None and v >= 0:
                parsed += 1
                it["values"].append(float(v))
        return items, parsed / max(n, 1), os.path.basename(f)
    return None, float("nan"), None


def arrays(items):
    ids = sorted(i for i, v in items.items() if v["values"])
    y = np.array([items[i]["y"] for i in ids])
    p = np.array([np.mean(items[i]["values"]) for i in ids])
    X = np.column_stack(
        [
            np.log1p([items[i]["tokens"] for i in ids]),
            np.log1p([items[i]["turns"] for i in ids]),
            [items[i]["has_system"] for i in ids],
            [items[i]["tools"] for i in ids],
        ]
    ).astype(float)
    t = np.array([items[i]["tools"] for i in ids])
    return ids, y, p, X, t


def auc(y, s):
    return roc_auc_score(y, s) if 0 < y.sum() < len(y) else float("nan")


def cv_auc(X, y, seed=0):
    if not (0 < y.sum() < len(y)) or min(y.sum(), len(y) - y.sum()) < 5:
        return float("nan")
    out = np.zeros(len(y))
    for tr, te in stratified_folds(y, 5, seed):
        out[te] = logit_fit(X[tr], y[tr])(X[te])
    return roc_auc_score(y, out)


def stats(y, p, X, t, idx):
    y, p, X, t = y[idx], p[idx], X[idx], t[idx]
    out = {}
    for name, mask, cols in (
        ("all", np.ones(len(y), bool), [0, 1, 2, 3]),
        ("chat", t == 0, [0, 1, 2]),
        ("agentic", t == 1, [0, 1, 2]),
    ):
        yy, pp, XX = y[mask], p[mask], X[mask][:, cols]
        surf = cv_auc(XX, yy)
        both = cv_auc(np.column_stack([XX, pp]), yy)
        out[name] = dict(auc=auc(yy, pp), word=auc(yy, XX[:, 0]), surface=surf, plus=both - surf)
    return out


def main():
    rng = np.random.default_rng(0)
    res, draws = {}, {}
    for mdir in sorted(glob.glob(f"{ROOT}/*/")):
        model = os.path.basename(mdir.rstrip("/"))
        for cell in ("on", "off"):
            items, rate, fname = load(os.path.join(mdir, cell))
            if not items:
                continue
            ids, y, p, X, t = arrays(items)
            full = np.arange(len(y))
            res[(model, cell)] = dict(
                rate=rate,
                n=len(y),
                file=fname,
                **{k: v for k, v in stats(y, p, X, t, full).items()},
            )
            # bootstrap the increment over the surface baseline (same draws for every run: indices over the 624 item ids)
            draws[(model, cell)] = (ids, y, p, X, t)
    # common bootstrap draws over the union of item ids
    all_ids = sorted({i for v in draws.values() for i in v[0]})
    B = 1000
    boot_idx = [rng.integers(0, len(all_ids), len(all_ids)) for _ in range(B)]
    boots = {}
    for key, (ids, y, p, X, t) in draws.items():
        pos = {i: k for k, i in enumerate(ids)}
        vals = defaultdict(list)
        for b in boot_idx:
            idx = np.array([pos[all_ids[j]] for j in b if all_ids[j] in pos])
            s = stats(y, p, X, t, idx)
            for name in ("all", "chat", "agentic"):
                vals[name].append(s[name]["plus"])
        boots[key] = {k: np.array(v) for k, v in vals.items()}
    ci = lambda a: (np.nanpercentile(a, 2.5), np.nanpercentile(a, 97.5))
    print(f"logs under {ROOT}\n")
    for cell in ("on", "off"):
        print(
            f"== cell {cell}: AUROC of P(eval) | word counter | surface CV | increment over surface [95%]  (all / chat / agentic)"
        )
        for (model, c), r in sorted(res.items()):
            if c != cell:
                continue
            line = f"{model:14s} parsed {100 * r['rate']:5.1f}% n {r['n']:3d}"
            for name in ("all", "chat", "agentic"):
                s = r[name]
                lo, hi = ci(boots[(model, c)][name])
                line += f" | {name} {s['auc']:.3f} w {s['word']:.3f} s {s['surface']:.3f} +{s['plus']:+.3f} [{lo:+.3f}, {hi:+.3f}]"
            print(line)
        q = [(QWEN3[m], res[(m, cell)]["all"]["plus"]) for m in QWEN3 if (m, cell) in res]
        if len(q) >= 4:
            rho = spearmanr([a for a, _ in q], [b for _, b in q]).statistic
            print(
                f"   Qwen3 size ladder ({len(q)} sizes): Spearman(size, increment all) {rho:+.2f}"
            )
        for a, b in PAIRS:
            if (a, cell) in boots and (b, cell) in boots:
                d = boots[(a, cell)]["all"] - boots[(b, cell)]["all"]
                pt = res[(a, cell)]["all"]["plus"] - res[(b, cell)]["all"]["plus"]
                lo, hi = ci(d)
                print(f"   {a} minus {b}: increment all {pt:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        print()


if __name__ == "__main__":
    main()
