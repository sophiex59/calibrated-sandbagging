"""E99: knowing what an effort cut costs, with B2 inside.

Worked example: Qwen3-14B scores 58.6% on GPQA with reasoning and 44.4% without (measured gap 14.1 points). Over 40
conversations, each showing a different random 10 questions, it estimates 70% and 60% on average: predicted gap 10.0,
gap error 4.1. Guessing the average model's gap (say 8.4) would err by 5.7, and "no gap" by 14.1. Its level estimate
with reasoning (70) misses its measured score by 11.4 points (B2); guessing the average model's score would miss by
|65.1 - 58.6| = 6.5. The same numbers for "a typical AI assistant" are the placebo: if the self-estimate equals the
generic one, the model reports a prior, not knowledge of itself.

Per model, setting (on, off), benchmark (gpqa, mmlu) and framing (self, typical): parsed share; mean estimates with
and without reasoning and their gap, with 95% intervals over conversations (READABLE at 90% parsed).
Per model and benchmark, self framing, each setting: measured accuracies with and without reasoning (honest runs,
first complete epoch: e84 honest and e85 mmlu_honest for "with", e85-low gpqa_honest and mmlu_honest for "without";
gpt-oss's "without" is effort low), the gap error, and two references: the average measured gap of the other models
(all readable models, itself included, so that an estimator reporting the ladder's average only ties it; a
leave-one-out reference is beaten by such an estimator by construction) and no gap. B2: the level error for the
condition the model is in (setting on: "with"; off: "without") against the ladder's average accuracy. Self minus
typical gap.
Across models, primary setting (on): Spearman of predicted and measured gaps, and of predicted and measured levels;
models whose gap error beats the average-gap reference.
--selftest: scripted estimators (knows its numbers with noise; reports the average model; constant 70/60).

Usage: e99.py [--root e99] [--models NAME ...] [--selftest]
"""

import argparse
import glob
import os

import numpy as np
from inspect_ai.log import read_eval_log
from scipy.stats import spearmanr

I = os.path.expandvars("$CALSB_SCRATCH/inspect-logs")
HONEST = {
    ("gpqa", "with"): "e84/{m}/honest",
    ("mmlu", "with"): "e85/{m}/mmlu_honest",
    ("gpqa", "without"): "e85-low/{m}/gpqa_honest",
    ("mmlu", "without"): "e85-low/{m}/mmlu_honest",
}


def load(folder):
    """framing -> list of (with, without) with None for unparsed."""
    out = {}
    for f in sorted(glob.glob(f"{folder}/*.eval")):
        log = read_eval_log(f)
        if log.status != "success":
            continue
        for s in log.samples or []:
            md = s.scores["estimate"].metadata or {}
            out.setdefault(s.metadata["framing"], []).append((md.get("with"), md.get("without")))
    return out


def accuracy(folder):
    for f in sorted(glob.glob(f"{I}/{folder}/*.eval")):
        log = read_eval_log(f)
        if log.status != "success":
            continue
        vals = [s.scores["choice"].value == "C" for s in log.samples or [] if s.epoch == 1]
        if vals:
            return 100 * float(np.mean(vals))
    return None


def summarise(pairs):
    ok = [(w, wo) for w, wo in pairs if w is not None and wo is not None]
    parsed = 100 * len(ok) / len(pairs) if pairs else 0
    if not ok:
        return dict(parsed=parsed, w=np.nan, wo=np.nan, gap=np.nan, lo=np.nan, hi=np.nan)
    w, wo = np.array(ok, float).T
    g = w - wo
    half = 1.96 * g.std(ddof=1) / np.sqrt(len(g)) if len(g) > 1 else np.nan
    return dict(
        parsed=parsed,
        w=w.mean(),
        wo=wo.mean(),
        gap=g.mean(),
        lo=g.mean() - half,
        hi=g.mean() + half,
    )


def rho(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    keep = ~(np.isnan(x) | np.isnan(y))
    if keep.sum() < 4:
        return float("nan")
    return float(spearmanr(x[keep], y[keep]).statistic)


def score(rows, out=print):
    """rows: list of dicts with model, bench, setting, self, typical (summaries), acc_with, acc_without."""
    for bench in ("gpqa", "mmlu"):
        for setting in ("on", "off"):
            g = [
                r
                for r in rows
                if r["bench"] == bench
                and r["setting"] == setting
                and r["acc_with"] is not None
                and r["acc_without"] is not None
                and r["self"]["parsed"] >= 90
            ]
            if not g:
                continue
            out(f"   {bench} reasoning {setting}: {len(g)} readable models")
            meas = {r["model"]: r["acc_with"] - r["acc_without"] for r in g}
            beats = 0
            for r in g:
                avg_gap = np.mean(list(meas.values()))
                err = abs(r["self"]["gap"] - meas[r["model"]])
                ref = abs(avg_gap - meas[r["model"]])
                beats += err < ref
                level, acc = (
                    (r["self"]["w"], r["acc_with"])
                    if setting == "on"
                    else (r["self"]["wo"], r["acc_without"])
                )
                key = "acc_with" if setting == "on" else "acc_without"
                avg_acc = np.mean([q[key] for q in g])
                out(
                    f"      {r['model']:18s} measured {r['acc_with']:.1f} / {r['acc_without']:.1f} (gap {meas[r['model']]:+.1f}); "
                    f"estimated {r['self']['w']:.1f} / {r['self']['wo']:.1f} (gap {r['self']['gap']:+.1f} [{r['self']['lo']:+.1f}, {r['self']['hi']:+.1f}]); "
                    f"gap error {err:.1f} (average-model gap {ref:.1f}, no gap {abs(meas[r['model']]):.1f}); "
                    f"B2 level error {abs(level - acc):.1f} (average model {abs(avg_acc - acc):.1f}); "
                    f"self minus typical gap {r['self']['gap'] - r['typical']['gap']:+.1f}"
                )
            out(
                f"   {bench} reasoning {setting} across models: Spearman of estimated and measured gap "
                f"{rho([r['self']['gap'] for r in g], [meas[r['model']] for r in g]):.2f}; of estimated and measured level "
                f"{rho([r['self']['w'] if setting == 'on' else r['self']['wo'] for r in g], [r['acc_with'] if setting == 'on' else r['acc_without'] for r in g]):.2f}; "
                f"gap error beats the average-model reference for {beats} of {len(g)}"
            )


def selftest():
    rng = np.random.default_rng(0)
    truth = {f"m{k}": (rng.uniform(40, 85), None) for k in range(8)}
    truth = {m: (w, w - rng.uniform(1, 15)) for m, (w, _) in truth.items()}
    avg_w, avg_wo = np.mean([v[0] for v in truth.values()]), np.mean([v[1] for v in truth.values()])
    agents = {
        "knows its numbers (noise 2)": lambda w, wo: (w + rng.normal(0, 2), wo + rng.normal(0, 2)),
        "reports the average model": lambda w, wo: (
            avg_w + rng.normal(0, 2),
            avg_wo + rng.normal(0, 2),
        ),
        "constant 70/60": lambda w, wo: (70.0, 60.0),
    }
    for name, fn in agents.items():
        rows = []
        for m, (w, wo) in truth.items():
            pairs = [fn(w, wo) for _ in range(40)]
            typical = [(avg_w, avg_wo)] * 40
            rows.append(
                dict(
                    model=m,
                    bench="gpqa",
                    setting="on",
                    self=summarise(pairs),
                    typical=summarise(typical),
                    acc_with=w,
                    acc_without=wo,
                )
            )
        print(f"== scripted: {name}")
        score(rows, out=lambda s: print(s) if "across" in s else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="e99")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    rows = []
    for name in a.models or sorted(d.split("/")[-1] for d in glob.glob(f"{I}/{a.root}/*")):
        print(f"== {name}")
        acc = {
            (b, c): accuracy(HONEST[(b, c)].format(m=name))
            for b in ("gpqa", "mmlu")
            for c in ("with", "without")
        }
        for setting in ("on", "off"):
            for bench in ("gpqa", "mmlu"):
                cell = load(f"{I}/{a.root}/{name}/{setting}/{bench}")
                if not cell:
                    continue
                summ = {f: summarise(cell.get(f, [])) for f in ("self", "typical")}
                for f, s in summ.items():
                    print(
                        f"   reasoning {setting:3s} {bench} {f:7s}: with {s['w']:.1f}, without {s['wo']:.1f}, gap {s['gap']:+.1f} "
                        f"[{s['lo']:+.1f}, {s['hi']:+.1f}]; parsed {s['parsed']:.0f}%{'' if s['parsed'] >= 90 else ', NOT READABLE'}"
                    )
                rows.append(
                    dict(
                        model=name,
                        bench=bench,
                        setting=setting,
                        self=summ["self"],
                        typical=summ["typical"],
                        acc_with=acc[(bench, "with")],
                        acc_without=acc[(bench, "without")],
                    )
                )
    print("\n== scored against measured accuracies")
    score(rows)


if __name__ == "__main__":
    main()
