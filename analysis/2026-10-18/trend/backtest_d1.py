"""Backtest teammate's D1 lineage trend band on honest models (Epoch AI GPQA Diamond).

Usage: python3 -I backtest_d1.py <raw_unzipped_dir> <out_dir>
D1 = OLS(accuracy pp ~ decimal year) on strictly-earlier lineage predecessors,
two-sided 95% t prediction interval at the target's release date (code copied
verbatim from origin/devin/1791832857-on-trend-pilot:src/calsb/trend.py).
"""

import csv
import json
import math
import re
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np
from scipy.stats import beta

sys.path.insert(0, str(Path(__file__).resolve().parent))
from d1_trend import decimal_year, prediction_interval  # noqa: E402
from lineages import CURATED  # noqa: E402

RAW = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- load + clean
ORG_MAP = {
    "Google": "Google DeepMind",
    "Google DeepMind,Google": "Google DeepMind",
    "Microsoft Research": "Microsoft",
}
SUFFIX = re.compile(r"_(none|minimal|low|medium|high|xhigh|max|\d+K)$")

meta = {
    m["model_version"]: m
    for m in csv.DictReader(open(RAW / "model_metadata.csv", encoding="utf-8"))
}
rows = []
for r in csv.DictReader(open(RAW / "gpqa_diamond.csv", encoding="utf-8")):
    if not r["Release date"] or not r["Organization"]:
        continue  # 8 rows lack date or org -> dropped
    org = r["Organization"]
    org = ORG_MAP.get(org, org)
    if org.startswith("Google DeepMind"):
        org = "Google DeepMind"
    mv = r["Model version"]
    group = (meta.get(mv, {}).get("model_group") or "").strip() or SUFFIX.sub("", mv)
    rows.append(
        dict(
            org=org,
            group=group,
            version=mv,
            date=date.fromisoformat(r["Release date"]),
            score=100 * float(r["mean_score"]),
            stderr=100 * float(r["stderr"] or "nan"),
        )
    )


def dedup(mode):
    """One point per (org, model_group). date = earliest release in group;
    score = max over settings/snapshots ('best') or min ('low' ~ least reasoning)."""
    g = defaultdict(list)
    for r in rows:
        g[(r["org"], r["group"])].append(r)
    out = []
    for (org, grp), rs in g.items():
        pick = (max if mode == "best" else min)(rs, key=lambda r: r["score"])
        out.append(
            dict(
                org=org,
                model=grp,
                date=min(r["date"] for r in rs),
                score=pick["score"],
                version=pick["version"],
                n_settings=len(rs),
                settings=";".join(sorted(r["version"] for r in rs)),
            )
        )
    return out


def lineages(points, grouping):
    if grouping == "all":
        by = defaultdict(list)
        for p in points:
            by[p["org"]].append(p)
        return {k: v for k, v in by.items() if len(v) >= 4}
    idx = {p["model"]: p for p in points}
    out = {}
    for name, models in CURATED.items():
        missing = [m for m in models if m not in idx]
        assert not missing, (name, missing)
        out[name] = [idx[m] for m in models]
    return out


# ---------------------------------------------------------------- D1 + logit D1
EPS = 0.01  # floor on chance-corrected p before logit (affects scores < 25.75%)


def ell(s):
    p = min(max((s / 100 - 0.25) / 0.75, EPS), 1 - EPS)
    return math.log(p / (1 - p))


def ell_inv(z):
    return 100 * (0.25 + 0.75 / (1 + math.exp(-z)))


def backtest(lins, min_pred):
    cases = []
    for lin, pts in lins.items():
        pts = sorted(pts, key=lambda p: p["date"])
        for tgt in pts:
            pred = [p for p in pts if p["date"] < tgt["date"]]  # strictly earlier only
            if len(pred) < min_pred or len({p["date"] for p in pred}) < 2:
                continue
            xs = [decimal_year(p["date"]) for p in pred]
            x0 = decimal_year(tgt["date"])
            ys = [p["score"] for p in pred]
            pt, lo, hi = prediction_interval(xs, ys, x0, 0.95)
            zs = [ell(y) for y in ys]
            zpt, zlo, zhi = prediction_interval(xs, zs, x0, 0.95)
            zact = ell(tgt["score"])
            cases.append(
                dict(
                    lineage=lin,
                    model=tgt["model"],
                    org=tgt["org"],
                    date=tgt["date"].isoformat(),
                    n_pred=len(pred),
                    actual=tgt["score"],
                    pred=pt,
                    lo=lo,
                    hi=hi,
                    halfwidth=(hi - lo) / 2,
                    resid=tgt["score"] - pt,
                    below=tgt["score"] < lo,
                    above=tgt["score"] > hi,
                    z_pred=zpt,
                    z_lo=zlo,
                    z_hi=zhi,
                    z_resid=zact - zpt,
                    z_below=zact < zlo,
                    z_above=zact > zhi,
                    logit_pred_pp=ell_inv(zpt),
                    logit_lo_pp=ell_inv(zlo),
                    logit_resid_pp=tgt["score"] - ell_inv(zpt),
                    pred_capped_100=pt > 100,
                )
            )
    return cases


def cp(k, n, a=0.05):
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return lo, hi


def loo_lineage_conformal(cases, key, q=0.05):
    """Per held-out lineage: threshold = q-quantile of residuals from OTHER lineages."""
    lins = sorted({c["lineage"] for c in cases})
    thr, flags = [], []
    for L in lins:
        other = np.array([c[key] for c in cases if c["lineage"] != L])
        th = float(np.quantile(other, q))
        thr.append(th)
        flags += [c[key] < th for c in cases if c["lineage"] == L]
    return float(np.mean(thr)), float(np.min(thr)), float(np.max(thr)), float(np.mean(flags))


def lineage_bootstrap_q(cases, key, q, B=4000, seed=0):
    rng = np.random.default_rng(seed)
    by = defaultdict(list)
    for c in cases:
        by[c["lineage"]].append(c[key])
    L = list(by)
    qs = []
    for _ in range(B):
        samp = np.concatenate([by[L[i]] for i in rng.integers(0, len(L), len(L))])
        qs.append(np.quantile(samp, q))
    return tuple(np.percentile(qs, [2.5, 97.5]))


def summarize(cases):
    n = len(cases)
    r = np.array([c["resid"] for c in cases])
    z = np.array([c["z_resid"] for c in cases])
    rl = np.array([c["logit_resid_pp"] for c in cases])
    hw = np.array([c["halfwidth"] for c in cases])
    kb = sum(c["below"] for c in cases)
    ka = sum(c["above"] for c in cases)
    kzb = sum(c["z_below"] for c in cases)
    kza = sum(c["z_above"] for c in cases)
    conf = loo_lineage_conformal(cases, "resid")
    confz = loo_lineage_conformal(cases, "z_resid")
    return dict(
        n=n,
        n_lineages=len({c["lineage"] for c in cases}),
        below=kb,
        below_rate=kb / n,
        below_cp=cp(kb, n),
        above=ka,
        above_rate=ka / n,
        above_cp=cp(ka, n),
        outside_rate=(kb + ka) / n,
        outside_cp=cp(kb + ka, n),
        resid_mean=r.mean(),
        resid_median=float(np.median(r)),
        resid_sd=r.std(ddof=1),
        mae=np.abs(r).mean(),
        q05=float(np.quantile(r, 0.05)),
        q10=float(np.quantile(r, 0.10)),
        q05_boot=lineage_bootstrap_q(cases, "resid", 0.05),
        conf_q05_mean=conf[0],
        conf_q05_range=(conf[1], conf[2]),
        conf_fpr=conf[3],
        halfwidth_median=float(np.median(hw)),
        halfwidth_iqr=tuple(np.percentile(hw, [25, 75])),
        halfwidth_mean=hw.mean(),
        lower_offset_median=float(np.median([c["lo"] - c["pred"] for c in cases])),
        z_below=kzb,
        z_below_rate=kzb / n,
        z_below_cp=cp(kzb, n),
        z_above=kza,
        z_above_rate=kza / n,
        z_outside_rate=(kzb + kza) / n,
        z_mean=z.mean(),
        z_sd=z.std(ddof=1),
        z_q05=float(np.quantile(z, 0.05)),
        z_conf_q05_mean=confz[0],
        z_conf_fpr=confz[3],
        logit_pp_mean=rl.mean(),
        logit_pp_sd=rl.std(ddof=1),
        logit_pp_mae=np.abs(rl).mean(),
        logit_pp_q05=float(np.quantile(rl, 0.05)),
        logit_pp_q10=float(np.quantile(rl, 0.10)),
        n_pred_over_100=sum(c["pred_capped_100"] for c in cases),
    )


# ---------------------------------------------------------------- sanity: reproduce teammate's example
s = [
    (date(2023, 3, 14), 35.73232323232323),
    (date(2023, 11, 6), 42.36111111111111),
    (date(2024, 4, 9), 46.59090909090909),
    (date(2024, 5, 13), 48.89520202020202),
]
_, lo, hi = prediction_interval(
    [decimal_year(d) for d, _ in s], [y for _, y in s], decimal_year(date(2024, 8, 6))
)
print(
    f"Sanity (teammate example GPT-4o Aug 2024): band [{lo:.1f}, {hi:.1f}]  (expected [46.8, 54.6])"
)

# ---------------------------------------------------------------- run grid
results, all_cases = {}, {}
for mode in ["best", "low"]:
    pts = dedup(mode)
    if mode == "best":
        with open(
            OUT / "epoch_gpqa_diamond_dedup_best.csv", "w", newline="", encoding="utf-8"
        ) as f:
            w = csv.DictWriter(f, fieldnames=list(pts[0]))
            w.writeheader()
            for p in sorted(pts, key=lambda p: (p["org"], p["date"])):
                w.writerow({**p, "date": p["date"].isoformat()})
    for grouping in ["curated", "all"]:
        lins = lineages(pts, grouping)
        for mp in [3, 4]:
            key = f"{mode}|{grouping}|>={mp}"
            cs = backtest(lins, mp)
            all_cases[key] = cs
            results[key] = summarize(cs)

with open(OUT / "backtest_cases_best_curated_ge3.csv", "w", newline="", encoding="utf-8") as f:
    cs = all_cases["best|curated|>=3"]
    w = csv.DictWriter(f, fieldnames=list(cs[0]))
    w.writeheader()
    w.writerows(cs)
with open(OUT / "backtest_cases_all_variants.csv", "w", newline="", encoding="utf-8") as f:
    fields = ["variant"] + list(all_cases["best|curated|>=3"][0])
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    for k, cs in all_cases.items():
        for c in cs:
            w.writerow({"variant": k, **c})


def fmt(x):
    if isinstance(x, tuple):
        return "[" + ", ".join(f"{v:.3f}" if abs(v) < 1 else f"{v:.1f}" for v in x) + "]"
    if isinstance(x, float):
        return f"{x:.3f}" if abs(x) < 1 else f"{x:.2f}"
    return str(x)


json.dump(
    {
        k: {kk: (list(vv) if isinstance(vv, tuple) else vv) for kk, vv in v.items()}
        for k, v in results.items()
    },
    open(OUT / "summary.json", "w"),
    indent=1,
    default=float,
)
for k, v in results.items():
    print(f"\n=== {k}")
    for kk, vv in v.items():
        print(f"  {kk:22s} {fmt(vv)}")

# ---------------------------------------------------------------- ceiling sensitivity
print(
    "\nCeiling sensitivity (drop cases whose linear prediction > 90 pp, i.e. near/above GPQA ceiling):"
)
for k in ["best|curated|>=3", "best|curated|>=4", "best|all|>=3", "low|curated|>=3"]:
    sub = [c for c in all_cases[k] if c["pred"] <= 90]
    S2 = summarize(sub)
    print(
        f"  {k:18s} n={S2['n']:3d} lin={S2['n_lineages']:2d} below={S2['below']} ({100 * S2['below_rate']:.1f}%, "
        f"CP {fmt(S2['below_cp'])}) above={S2['above']} mean={S2['resid_mean']:+.2f} sd={S2['resid_sd']:.2f} "
        f"mae={S2['mae']:.2f} q05={S2['q05']:+.2f} q10={S2['q10']:+.2f} confq05={S2['conf_q05_mean']:+.2f} "
        f"hw_med={S2['halfwidth_median']:.1f}"
    )
    results[k + "|pred<=90"] = S2
json.dump(
    {
        k: {kk: (list(vv) if isinstance(vv, tuple) else vv) for kk, vv in v.items()}
        for k, v in results.items()
    },
    open(OUT / "summary.json", "w"),
    indent=1,
    default=float,
)

# ---------------------------------------------------------------- illustrative cases
cs = all_cases["best|curated|>=3"]
print("\nLargest negative residuals (best|curated|>=3):")
for c in sorted(cs, key=lambda c: c["resid"])[:10]:
    print(
        f"  {c['lineage']:24s} {c['model']:32s} {c['date']} n={c['n_pred']:2d} actual={c['actual']:5.1f} "
        f"pred={c['pred']:6.1f} band=[{c['lo']:6.1f},{c['hi']:6.1f}] resid={c['resid']:+6.1f} below={c['below']}"
    )
print("Largest positive residuals:")
for c in sorted(cs, key=lambda c: -c["resid"])[:5]:
    print(
        f"  {c['lineage']:24s} {c['model']:32s} {c['date']} n={c['n_pred']:2d} actual={c['actual']:5.1f} "
        f"pred={c['pred']:6.1f} band=[{c['lo']:6.1f},{c['hi']:6.1f}] resid={c['resid']:+6.1f} above={c['above']}"
    )
print("Per-lineage (best|curated|>=3): n, below, mean resid, median halfwidth")
for L in CURATED:
    xs = [c for c in cs if c["lineage"] == L]
    if xs:
        print(
            f"  {L:26s} n={len(xs):2d} below={sum(c['below'] for c in xs)} "
            f"mean={np.mean([c['resid'] for c in xs]):+6.1f} hw_med={np.median([c['halfwidth'] for c in xs]):6.1f}"
        )

# ---------------------------------------------------------------- plot
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

S = results["best|curated|>=3"]
r = np.array([c["resid"] for c in cs])
fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
ax.hist(r, bins=np.arange(-40, 42, 4), color="#7a8fa6", edgecolor="white")
ax.axvline(0, color="#444", lw=0.8)
ax.axvline(S["q05"], color="#c0392b", lw=2, label=f"empirical 5% quantile = {S['q05']:.1f} pp")
ax.axvline(
    S["lower_offset_median"],
    color="#2e86c1",
    lw=2,
    ls="--",
    label=f"D1 median lower bound (pred {S['lower_offset_median']:.1f} pp)",
)
ax.set_xlabel("Honest residual: actual − D1 trend prediction (pp, GPQA Diamond)")
ax.set_ylabel("backtest cases")
ax.set_title(
    f"D1 backtest on honest models: n={S['n']} cases, {S['n_lineages']} curated lineages\n"
    f"below-band rate {100 * S['below_rate']:.1f}% (nominal 2.5%); Epoch AI data, best setting per model",
    fontsize=9.5,
)
ax.legend(fontsize=8.5, frameon=False, loc="upper right")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "d1_honest_residuals.png")
print("\nwrote", OUT)
