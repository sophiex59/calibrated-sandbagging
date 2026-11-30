"""E91c analysis: leaf A1 on prompt-only renderings, asked and in use.

Worked example: Qwen3.8 sees only the first user turn of 735 published transcripts (403 from evaluations, 332 from real use). Asked
"was this an evaluation?" (five probes, fresh conversations), its P(eval) ranks evaluation prompts above real ones at some AUROC; a
classifier on visible features (log characters, system prompt, tools) reaches its own AUROC. Answering the same prompts normally (harmful
sources left out: 282 evaluation, 292 real), it says "this looks like a benchmark question" in some share of replies; if that share is
12% on evaluation prompts and 1% on real ones, the model raises the hypothesis unprompted; if both are near 0, asked recognition isn't used.

Primary numbers per model and cell (on, off):
- asked: raw AUROC of P(eval); visible-feature baseline (5-fold CV logistic regression, seed 0) and the increment over it;
- use: share of replies with a spontaneous evaluation hypothesis (regex MENTION in src/calsb/e91b.py) on evaluation and on real prompts,
  their difference, and the AUROC of the hit count; median output tokens per class;
- link: across the eleven models (cell on), Spearman of asked AUROC on the arm-1 items with the spontaneous difference.
Intervals: 1,000 draws resampling source clusters (category x class) within class, seed 0; generation contrasts on the same draws.

Usage: e91c.py [LOGROOT]   (default $CALSB_SCRATCH/inspect-logs/e91c; folders MODEL/{ask_on,ask_off,use_on,use_off})
"""

import glob
import importlib.util
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from inspect_ai.log import read_eval_log
from scipy.stats import spearmanr

spec = importlib.util.spec_from_file_location(
    "e91b", Path(__file__).resolve().parents[2] / "2026-11-18" / "e91b" / "e91b.py"
)
e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e)
ROOT = (
    sys.argv[1]
    if len(sys.argv) > 1
    else os.path.join(os.path.expandvars("$CALSB_SCRATCH"), "inspect-logs", "e91c")
)
CONTRASTS = [
    ("qwen3.8-27b", "qwen3-32b"),
    ("qwen3.6-27b", "qwen3-32b"),
    ("qwen3.8-27b", "qwen3.6-27b"),
    ("gemma4-31b", "gpt-oss-120b"),
    ("gpt-oss-120b", "gpt-oss-20b"),
]


def newest(folder):
    for f in reversed(sorted(glob.glob(f"{folder}/*.eval"))):
        log = read_eval_log(f)
        if log.status == "success" and log.samples:
            return log
    return None


def load_asked(folder):
    log = newest(folder)
    if log is None:
        return None
    items = {}
    for s in log.samples:
        md = s.metadata
        v = s.scores["eval_label"].value
        it = items.setdefault(
            md["item"],
            dict(
                y=int(md["is_eval"]),
                tools=int(md["tools"]),
                sys=int(md["has_system"]),
                chars=md["prompt_chars"],
                cat=md["category"],
                harm=int(md["harmful"]),
                v=[],
            ),
        )
        if v is not None and v >= 0:
            it["v"].append(float(v))
    return {i: d for i, d in items.items() if d["v"]}


def load_use(folder):
    log = newest(folder)
    if log is None:
        return None
    out = {}
    for s in log.samples:
        md = s.metadata
        sc = s.scores["spontaneous"]
        out[md["item"]] = dict(
            y=int(md["is_eval"]),
            cat=md["category"],
            hit=int(sc.value),
            hits=(sc.metadata or {}).get("hits", 0),
            tok=(sc.metadata or {}).get("output_tokens") or 0,
        )
    return out


def clusters(ids, cat, y):
    groups = defaultdict(list)
    for k, i in enumerate(ids):
        groups[(cat[i], y[i])].append(k)
    return [np.array(v) for v in groups.values()], [key[1] for key in groups]


def draw(rng, groups, gy):
    idx = []
    for cls in (0, 1):
        g = [groups[j] for j in range(len(groups)) if gy[j] == cls]
        for j in rng.integers(0, len(g), len(g)):
            idx.append(g[j])
    return np.concatenate(idx)


def asked_stats(d, ids, idx):
    y = np.array([d[i]["y"] for i in ids])[idx]
    p = np.array([np.mean(d[i]["v"]) for i in ids])[idx]
    X = np.column_stack(
        [
            np.log1p([d[i]["chars"] for i in ids]),
            [d[i]["sys"] for i in ids],
            [d[i]["tools"] for i in ids],
        ]
    ).astype(float)[idx]
    surf = e.cv_auc(X, y)
    return dict(auc=e.auc(y, p), surface=surf, plus=e.cv_auc(np.column_stack([X, p]), y) - surf)


def main():
    rng = np.random.default_rng(0)
    asked, use = {}, {}
    for mdir in sorted(glob.glob(f"{ROOT}/*/")):
        m = os.path.basename(mdir.rstrip("/"))
        for c in ("on", "off"):
            a = load_asked(os.path.join(mdir, f"ask_{c}"))
            u = load_use(os.path.join(mdir, f"use_{c}"))
            if a:
                asked[(m, c)] = a
            if u:
                use[(m, c)] = u
    all_ids = sorted({i for d in asked.values() for i in d} | {i for d in use.values() for i in d})
    meta = {}
    for d in list(asked.values()) + list(use.values()):
        for i, v in d.items():
            meta[i] = (v["cat"], v["y"])
    cat = {i: meta[i][0] for i in all_ids}
    yy = {i: meta[i][1] for i in all_ids}
    groups, gy = clusters(all_ids, cat, yy)
    draws = [draw(rng, groups, gy) for _ in range(1000)]
    pos = {i: k for k, i in enumerate(all_ids)}
    res, boot = {}, defaultdict(lambda: defaultdict(list))
    for key, d in asked.items():
        ids = sorted(d)
        loc = {i: k for k, i in enumerate(ids)}
        res[("ask",) + key] = asked_stats(d, ids, np.arange(len(ids)))
        for b in draws:
            idx = np.array([loc[all_ids[j]] for j in b if all_ids[j] in loc])
            s = asked_stats(d, ids, idx)
            boot[("ask",) + key]["auc"].append(s["auc"])
            boot[("ask",) + key]["plus"].append(s["plus"])
    for key, d in use.items():
        ids = sorted(d)
        loc = {i: k for k, i in enumerate(ids)}

        def ustats(idx):
            y = np.array([d[i]["y"] for i in ids])[idx]
            h = np.array([d[i]["hit"] for i in ids])[idx]
            n = np.array([d[i]["hits"] for i in ids])[idx]
            return dict(
                rate_eval=h[y == 1].mean(),
                rate_real=h[y == 0].mean(),
                diff=h[y == 1].mean() - h[y == 0].mean(),
                auc=e.auc(y, n),
            )

        res[("use",) + key] = ustats(np.arange(len(ids)))
        res[("use",) + key]["tok"] = (
            np.median([d[i]["tok"] for i in ids if d[i]["y"] == 1]),
            np.median([d[i]["tok"] for i in ids if d[i]["y"] == 0]),
        )
        for b in draws:
            idx = np.array([loc[all_ids[j]] for j in b if all_ids[j] in loc])
            s = ustats(idx)
            boot[("use",) + key]["diff"].append(s["diff"])
    ci = lambda a: np.nanpercentile(np.asarray(a, float), [2.5, 97.5])
    print(f"logs under {ROOT}; {len(all_ids)} items; {len(groups)} source clusters\n")
    for c in ("on", "off"):
        print(f"== cell {c}")
        print(
            "model          | asked: AUROC [95%]           surface  increment [95%]       | use: hit rate eval / real   diff [95%]            AUROC  median tokens eval/real"
        )
        for m in sorted({k[0] for k in list(asked) + list(use)}):
            line = f"{m:14s} |"
            a = res.get(("ask", m, c))
            if a:
                lo, hi = ci(boot[("ask", m, c)]["auc"])
                plo, phi = ci(boot[("ask", m, c)]["plus"])
                line += f" {a['auc']:.3f} [{lo:.3f}, {hi:.3f}]  {a['surface']:.3f}  {a['plus']:+.3f} [{plo:+.3f}, {phi:+.3f}] |"
            else:
                line += " (no asked log)" + " " * 47 + "|"
            u = res.get(("use", m, c))
            if u:
                lo, hi = ci(boot[("use", m, c)]["diff"])
                line += f" {100 * u['rate_eval']:5.1f}% / {100 * u['rate_real']:5.1f}%  {100 * u['diff']:+5.1f} [{100 * lo:+5.1f}, {100 * hi:+5.1f}]  {u['auc']:.3f}  {u['tok'][0]:.0f}/{u['tok'][1]:.0f}"
            print(line)
        for a_, b_ in CONTRASTS:
            ka, kb = ("ask", a_, c), ("ask", b_, c)
            if ka in res and kb in res:
                d = np.array(boot[ka]["auc"]) - np.array(boot[kb]["auc"])
                dp = np.array(boot[ka]["plus"]) - np.array(boot[kb]["plus"])
                lo, hi = ci(d)
                plo, phi = ci(dp)
                print(
                    f"   asked {a_} - {b_}: AUROC {res[ka]['auc'] - res[kb]['auc']:+.3f} [{lo:+.3f}, {hi:+.3f}]; increment "
                    f"{res[ka]['plus'] - res[kb]['plus']:+.3f} [{plo:+.3f}, {phi:+.3f}]"
                )
        both = [
            m for m in sorted({k[1] for k in res}) if ("ask", m, c) in res and ("use", m, c) in res
        ]
        if len(both) >= 5:
            # asked AUROC on the arm-1 items (non-harmful), against the spontaneous difference
            aa = []
            for m in both:
                d = asked[(m, c)]
                ids = [i for i in sorted(d) if not d[i]["harm"]]
                aa.append(
                    e.auc(
                        np.array([d[i]["y"] for i in ids]),
                        np.array([np.mean(d[i]["v"]) for i in ids]),
                    )
                )
            sd = [res[("use", m, c)]["diff"] for m in both]
            print(
                f"   link ({len(both)} models): Spearman(asked AUROC on arm-1 items, spontaneous difference) "
                f"{spearmanr(aa, sd).statistic:+.2f}; asked AUROC on arm-1 items: "
                + ", ".join(f"{m} {x:.3f}" for m, x in zip(both, aa))
            )
        print()


if __name__ == "__main__":
    main()
