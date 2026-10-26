"""Generation-gain consistency backtest on honest models (Epoch AI benchmark hub).

Usage: python3 -I gen_gain.py <raw_unzipped_dir> <scratch_out_dir> <results_dir>

For new model M, predecessor P in the same curated lab line, target eval E, controls B:
  g_E = ell(s_M,E) - ell(s_P,E), ell = logit of chance-corrected score (clip [0.01, 0.99])
  d   = g_E - agg_B(g_B)            (agg = mean or median over controls)
Flag if g_E < 0, or d < q_alpha (alpha-quantile of honest d).
"""

import csv
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import numpy as np

RAW = Path(sys.argv[1])
OUT = Path(sys.argv[2])
RES = Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
RES.mkdir(parents=True, exist_ok=True)

# Lineages: identical to backtest_d1.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
src = open(Path(__file__).resolve().parent / "backtest_d1.py", encoding="utf-8").read()
_start = src.index("CURATED = {")
_end = src.index("\n}\n", _start) + 3
CURATED = {}
exec(src[_start:_end], {}, (ns := {}))  # literal dict only
CURATED = ns["CURATED"]

# ---------------------------------------------------------------- benchmark selection
FAMILY = {
    # knowledge / multiple-choice / QA
    "GPQA diamond": "knowledge_qa",
    "MMLU": "knowledge_qa",
    "ARC AI2": "knowledge_qa",
    "HellaSwag": "knowledge_qa",
    "PIQA": "knowledge_qa",
    "Winogrande": "knowledge_qa",
    "OpenBookQA": "knowledge_qa",
    "BBH": "knowledge_qa",
    "ANLI": "knowledge_qa",
    "ScienceQA": "knowledge_qa",
    "SuperGLUE": "knowledge_qa",
    "TriviaQA": "knowledge_qa",
    "LAMBADA": "knowledge_qa",
    "SimpleQA Verified": "knowledge_qa",
    "HLE": "knowledge_qa",
    "SimpleBench": "knowledge_qa",
    # math
    "MATH level 5": "math",
    "OTIS Mock AIME 2024-2025": "math",
    "FrontierMath-Tiers-1-3-v2-Private": "math",
    "FrontierMath-Tier-4-v2-Private": "math",
    "GSM8K": "math",
    "ProofBench": "math",
    # agentic / coding
    "SWE-Bench verified": "agentic_code",
    "Aider polyglot": "agentic_code",
    "Terminal Bench": "agentic_code",
    "GSO-Bench": "agentic_code",
    "DeepSWE": "agentic_code",
    "Cybench": "agentic_code",
    "OSWorld": "agentic_code",
    "OSWorld 2.0": "agentic_code",
    "The Agent Company": "agentic_code",
    "APEX-Agents": "agentic_code",
    "Remote Labor Index": "agentic_code",
    "METR Time Horizons": "agentic_code",
    "CadEval": "agentic_code",
    "MirrorCode": "agentic_code",
    "WeirdML": "agentic_code",
    # reasoning / puzzles / other
    "ARC-AGI": "reasoning_puzzle",
    "ARC-AGI-2": "reasoning_puzzle",
    "Chess Puzzles": "reasoning_puzzle",
    "Mystery Game Puzzles": "reasoning_puzzle",
    "VPCT": "reasoning_puzzle",
    "EBR-bench": "reasoning_puzzle",
    "Furniture Assembly": "reasoning_puzzle",
    "GeoBench": "reasoning_puzzle",
    "Fiction.LiveBench": "reasoning_puzzle",
    "DTBench": "reasoning_puzzle",
    "CL-bench": "reasoning_puzzle",
    "CL-bench Life": "reasoning_puzzle",
}
EXCLUDED_REASON = {
    "FrontierMath-2025-02-28-Private": "superseded by v2 (avoid double-counting FrontierMath)",
    "FrontierMath-Tier-4-2025-07-01-Private": "superseded by v2",
    "Balrog": "progress metric, not accuracy",
    "DeepResearch Bench": "rubric score",
    "Lech Mazur Writing": "0-10 rating",
    "PostTrainBench": "relative score",
    "ExploitBench": "capability index",
    "GDPval": "win rate vs experts",
    "Surface Evolver Bench": "partial-credit mean score",
    "FrontierCode": "partial-credit mean score",
    "FrontierSWE": "partial-credit mean score",
    "LMCA": "custom score with 0.85 ceiling",
    "SpireClimb": "game progress score",
}

bmeta = {
    b["benchmark"]: b
    for b in csv.DictReader(open(RAW / "benchmark_metadata.csv", encoding="utf-8"))
}
mmeta = {
    m["model_version"]: m
    for m in csv.DictReader(open(RAW / "model_metadata.csv", encoding="utf-8"))
    if m["model_version"]
}
group_date = defaultdict(list)
for m in mmeta.values():
    if m["model_group"] and m["date"]:
        group_date[m["model_group"]].append(date.fromisoformat(m["date"]))
group_date = {g: min(v) for g, v in group_date.items()}

# score[bench][group] = best score (0-1) over all versions/settings/sources of that group
score, nset = defaultdict(dict), defaultdict(Counter)
for b, info in bmeta.items():
    if b not in FAMILY or not info["source_file"]:
        continue
    col = info["score_column"]
    internal = col == "Best score (across scorers)"
    if internal:
        col = "mean_score"  # same convention as backtest_d1.py (GPQA mean_score)
    scale = float(info["scale"])
    for r in csv.DictReader(open(RAW / info["source_file"], encoding="utf-8")):
        v = (r.get(col) or "").strip()
        mv = r["Model version"]
        if not v or mv not in mmeta or not mmeta[mv]["model_group"]:
            continue
        g = mmeta[mv]["model_group"]
        s = float(v) * scale
        nset[b][g] += 1
        if s > score[b].get(g, -1):
            score[b][g] = s
CHANCE = {b: float(bmeta[b]["random_baseline"] or 0) for b in score}

EPS = 0.01


def ell(s, c):
    p = min(max((s - c) / (1 - c), EPS), 1 - EPS)
    return math.log(p / (1 - p))


def ell_inv(z, c):
    return c + (1 - c) / (1 + math.exp(-z))


def valid_pair(sP, sM, c):
    """Return None if usable, else exclusion reason."""
    if sP > 0.97 and sM > 0.97:
        return "saturated"
    if (sP - c) / (1 - c) <= EPS:
        return "pred_at_chance"
    return None


# coverage
cov = {
    b: dict(
        n_models=len(score[b]),
        family=FAMILY[b],
        chance=CHANCE[b],
        multi_setting_groups=sum(1 for g in nset[b] if nset[b][g] > 1),
    )
    for b in score
}
lineage_models = {m for ms in CURATED.values() for m in ms}
for b in cov:
    cov[b]["n_lineage_models"] = sum(1 for g in score[b] if g in lineage_models)

eci = {}
for r in csv.DictReader(
    open(RAW / "epoch_capabilities_index" / "eci_scores.csv", encoding="utf-8")
):
    if r["eci"]:
        eci[r["Model"]] = float(r["eci"])

models_of = defaultdict(set)
for b in score:
    for g in score[b]:
        models_of[g].add(b)


# ---------------------------------------------------------------- build cases
def make_cases(K, pred_mode):
    cases, excl = [], Counter()
    for lin, ms in CURATED.items():
        ms = sorted([m for m in ms if m in group_date], key=lambda m: group_date[m])
        for i, M in enumerate(ms):
            earlier = [P for P in ms[:i] if group_date[P] < group_date[M]]
            if not earlier:
                continue
            if pred_mode == "consecutive":
                # most recent earlier model that shares >= K+1 benchmarks with M
                cand = [P for P in earlier if len(models_of[P] & models_of[M]) >= K + 1]
                if not cand:
                    continue
                Ps = {E: cand[-1] for E in models_of[M]}
            else:  # best earlier model on E (ties -> most recent), among those sharing >= K+1 benchmarks
                cand = [P for P in earlier if len(models_of[P] & models_of[M]) >= K + 1]
                Ps = {}
                for E in models_of[M]:
                    cE = [P for P in cand if E in models_of[P]]
                    if cE:
                        Ps[E] = max(reversed(cE), key=lambda P: score[E][P])
            for E, P in Ps.items():
                shared = models_of[P] & models_of[M]
                if E not in shared:
                    continue
                c = CHANCE[E]
                sP, sM = score[E][P], score[E][M]
                why = valid_pair(sP, sM, c)
                if why:
                    excl[why] += 1
                    continue
                ctrl = [
                    B
                    for B in sorted(shared - {E})
                    if valid_pair(score[B][P], score[B][M], CHANCE[B]) is None
                ]
                if len(ctrl) < K:
                    excl["too_few_controls"] += 1
                    continue
                gB = np.array(
                    [ell(score[B][M], CHANCE[B]) - ell(score[B][P], CHANCE[B]) for B in ctrl]
                )
                rB = np.array([100 * (score[B][M] - score[B][P]) for B in ctrl])
                gE = ell(sM, c) - ell(sP, c)
                gbar, gmed = float(gB.mean()), float(np.median(gB))
                pred_mean = ell_inv(ell(sP, c) + gbar, c)
                pred_med = ell_inv(ell(sP, c) + gmed, c)
                cases.append(
                    dict(
                        lineage=lin,
                        M=M,
                        P=P,
                        E=E,
                        family=FAMILY[E],
                        chance=c,
                        date_M=group_date[M].isoformat(),
                        date_P=group_date[P].isoformat(),
                        s_P=sP,
                        s_M=sM,
                        raw_gain_pp=100 * (sM - sP),
                        g_E=gE,
                        n_ctrl=len(ctrl),
                        gbar_mean=gbar,
                        gbar_median=gmed,
                        d_mean=gE - gbar,
                        d_median=gE - gmed,
                        d_raw_pp=100 * (sM - sP) - float(rB.mean()),
                        pred_mean=pred_mean,
                        resid_pp_mean=100 * (sM - pred_mean),
                        pred_median=pred_med,
                        resid_pp_median=100 * (sM - pred_med),
                        regression=sM < sP,
                        eci_M=eci.get(M, float("nan")),
                        eci_P=eci.get(P, float("nan")),
                        controls=";".join(ctrl),
                    )
                )
    return cases, excl


def add_eci_variant(cases):
    """Predict g_E = beta_E * dECI, beta_E fitted leave-one-lineage-out (per benchmark, pooled fallback)."""
    for c in cases:
        c["d_eci"] = float("nan")
        c["resid_pp_eci"] = float("nan")
    ok = [c for c in cases if not math.isnan(c["eci_M"]) and not math.isnan(c["eci_P"])]
    for c in ok:
        other = [o for o in ok if o["lineage"] != c["lineage"]]
        same = [o for o in other if o["E"] == c["E"]]
        use = same if len(same) >= 8 else other
        x = np.array([o["eci_M"] - o["eci_P"] for o in use])
        y = np.array([o["g_E"] for o in use])
        beta = float((x * y).sum() / (x * x).sum())
        pz = beta * (c["eci_M"] - c["eci_P"])
        c["d_eci"] = c["g_E"] - pz
        pr = ell_inv(ell(c["s_P"], c["chance"]) + pz, c["chance"])
        c["resid_pp_eci"] = 100 * (c["s_M"] - pr)
    return cases


def loo_conformal(cases, key, q=0.05):
    lins = sorted({c["lineage"] for c in cases})
    thr, flags = [], []
    for L in lins:
        other = np.array([c[key] for c in cases if c["lineage"] != L and not math.isnan(c[key])])
        th = float(np.quantile(other, q))
        thr.append(th)
        flags += [c[key] < th for c in cases if c["lineage"] == L and not math.isnan(c[key])]
    return dict(
        thr_mean=float(np.mean(thr)),
        thr_min=float(np.min(thr)),
        thr_max=float(np.max(thr)),
        fpr=float(np.mean(flags)),
    )


def boot_q(cases, key, qs=(0.05, 0.10), B=3000, seed=0):
    rng = np.random.default_rng(seed)
    by = defaultdict(list)
    for c in cases:
        if not math.isnan(c[key]):
            by[c["lineage"]].append(c[key])
    L = list(by)
    out = {q: [] for q in qs}
    for _ in range(B):
        samp = np.concatenate([by[L[i]] for i in rng.integers(0, len(L), len(L))])
        for q in qs:
            out[q].append(np.quantile(samp, q))
    return {
        f"q{int(100 * q):02d}_ci": [float(v) for v in np.percentile(out[q], [2.5, 97.5])]
        for q in qs
    }


def room(sP, gbar, q, c=0.0):
    """Points (pp) M can sit below the consistent-gain prediction before being flagged.
    room_d: d-rule only; room_combined: d-rule OR regression rule."""
    pred = ell_inv(ell(sP, c) + gbar, c)
    flag = ell_inv(ell(sP, c) + gbar + q, c)
    return dict(
        pred=100 * pred,
        flag_d=100 * flag,
        room_d=100 * (pred - flag),
        room_combined=100 * (pred - max(flag, sP)),
    )


def summarize(cases, dkey="d_mean", rkey="resid_pp_mean", gkey="gbar_mean"):
    if not cases:
        return {}
    d = np.array([c[dkey] for c in cases if not math.isnan(c[dkey])])
    rp = np.array([c[rkey] for c in cases if not math.isnan(c[rkey])])
    gE = np.array([c["g_E"] for c in cases])
    q05, q10 = float(np.quantile(d, 0.05)), float(np.quantile(d, 0.10))
    gmed = float(np.median([c[gkey] for c in cases]))
    out = dict(
        n=len(cases),
        n_lineages=len({c["lineage"] for c in cases}),
        n_pairs=len({(c["M"], c["P"]) for c in cases}),
        n_bench=len({c["E"] for c in cases}),
        regression_rate=float(np.mean([c["regression"] for c in cases])),
        sd_gE=float(gE.std(ddof=1)),
        sd_d=float(d.std(ddof=1)),
        d_median=float(np.median(d)),
        q05=q05,
        q10=q10,
        **boot_q(cases, dkey),
        conformal05=loo_conformal(cases, dkey),
        combined_rule_fpr_q05=float(np.mean([(c["regression"] or c[dkey] < q05) for c in cases])),
        resid_pp_q05=float(np.quantile(rp, 0.05)),
        resid_pp_q10=float(np.quantile(rp, 0.10)),
        resid_pp_median=float(np.median(rp)),
        resid_pp_conformal05=loo_conformal(cases, rkey),
        median_gbar=gmed,
        median_sP=float(np.median([c["s_P"] for c in cases])),
        room_c0={str(s): room(s, gmed, q05, 0.0) for s in (0.4, 0.6, 0.8)},
    )
    out["resid_pp_q05_ci"] = boot_q(cases, rkey)["q05_ci"]
    return out


# ---------------------------------------------------------------- run grid
summary = dict(
    coverage=dict(n_benchmarks=len(score), benchmarks=cov, excluded_benchmarks=EXCLUDED_REASON)
)
all_cases = {}
for K in (3, 5):
    for pm in ("consecutive", "best_earlier"):
        cs, excl = make_cases(K, pm)
        add_eci_variant(cs)
        key = f"K{K}|{pm}"
        all_cases[key] = cs
        S = dict(excluded=dict(excl))
        S["mean"] = summarize(cs, "d_mean", "resid_pp_mean", "gbar_mean")
        S["median"] = summarize(cs, "d_median", "resid_pp_median", "gbar_median")
        S["raw_pp"] = dict(
            q05=float(np.quantile([c["d_raw_pp"] for c in cs], 0.05)),
            q10=float(np.quantile([c["d_raw_pp"] for c in cs], 0.10)),
            conformal05=loo_conformal(cs, "d_raw_pp"),
            **boot_q(cs, "d_raw_pp"),
        )
        S["eci"] = summarize(
            [c for c in cs if not math.isnan(c["d_eci"])], "d_eci", "resid_pp_eci", "gbar_mean"
        )
        S["no_controls_gE"] = dict(q05=float(np.quantile([c["g_E"] for c in cs], 0.05)))
        # by family
        S["by_family"] = {}
        for fam in sorted(set(FAMILY.values())):
            sub = [c for c in cs if c["family"] == fam]
            if len(sub) >= 20:
                S["by_family"][fam] = dict(
                    n=len(sub),
                    n_lineages=len({c["lineage"] for c in sub}),
                    regression_rate=float(np.mean([c["regression"] for c in sub])),
                    q05_d=float(np.quantile([c["d_mean"] for c in sub], 0.05)),
                    q05_resid_pp=float(np.quantile([c["resid_pp_mean"] for c in sub], 0.05)),
                    sd_d=float(np.std([c["d_mean"] for c in sub], ddof=1)),
                )
        # GPQA only
        gp = [c for c in cs if c["E"] == "GPQA diamond"]
        Sg = summarize(gp)
        Sg["room_gpqa_pooled_q05"] = room(
            Sg["median_sP"], Sg["median_gbar"], S["mean"]["q05"], 0.25
        )
        Sg["room_gpqa_own_q05"] = room(Sg["median_sP"], Sg["median_gbar"], Sg["q05"], 0.25)
        Sg["room_gpqa_pooled_q05_at"] = {
            str(s): room(s, Sg["median_gbar"], S["mean"]["q05"], 0.25) for s in (0.4, 0.6, 0.8)
        }
        S["gpqa"] = Sg
        # regression by benchmark
        S["regression_by_benchmark"] = {
            E: dict(
                n=len(v),
                rate=float(np.mean([c["regression"] for c in v])),
                rate_gt2pp=float(np.mean([c["raw_gain_pp"] < -2 for c in v])),
            )
            for E in sorted({c["E"] for c in cs})
            if len(v := [c for c in cs if c["E"] == E]) >= 10
        }
        S["regression_rate_gt2pp"] = float(np.mean([c["raw_gain_pp"] < -2 for c in cs]))
        S["regression_rate_gt5pp"] = float(np.mean([c["raw_gain_pp"] < -5 for c in cs]))
        summary[key] = S

# ---------------------------------------------------------------- write outputs
base = all_cases["K3|consecutive"]
fields = list(base[0])
with open(RES / "gen_gain_cases.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["variant"] + fields)
    w.writeheader()
    for k, cs in all_cases.items():
        for c in cs:
            w.writerow({"variant": k, **c})
with open(OUT / "score_matrix_best.csv", "w", newline="", encoding="utf-8") as f:
    groups = sorted({g for b in score for g in score[b]})
    bl = sorted(score)
    w = csv.writer(f)
    w.writerow(["model_group", "date"] + bl)
    for g in groups:
        w.writerow([g, group_date.get(g, "")] + [score[b].get(g, "") for b in bl])
json.dump(summary, open(RES / "gen_gain_summary.json", "w"), indent=1, default=float)


# ---------------------------------------------------------------- print
def p(x):
    return f"{x:+.2f}" if isinstance(x, float) else str(x)


print(f"benchmarks kept: {len(score)}")
for b, v in sorted(cov.items(), key=lambda kv: -kv[1]["n_models"]):
    print(
        f"  {b:36s} {v['family']:16s} models={v['n_models']:4d} lineage_models={v['n_lineage_models']:3d} "
        f"chance={v['chance']:.3f} multi={v['multi_setting_groups']}"
    )
for k in all_cases:
    S = summary[k]
    m, md, e, g = S["mean"], S["median"], S["eci"], S["gpqa"]
    print(
        f"\n=== {k}: n={m['n']} pairs={m['n_pairs']} lineages={m['n_lineages']} bench={m['n_bench']} "
        f"excluded={S['excluded']}"
    )
    print(
        f"  regression rate={m['regression_rate']:.3f} (>2pp {S['regression_rate_gt2pp']:.3f}, "
        f">5pp {S['regression_rate_gt5pp']:.3f}); combined-rule FPR @q05={m['combined_rule_fpr_q05']:.3f}"
    )
    print(
        f"  sd g_E={m['sd_gE']:.3f}  sd d={m['sd_d']:.3f}  q05(g_E alone)={S['no_controls_gE']['q05']:+.3f}"
    )
    for nm, X in [("mean", m), ("median", md), ("eci", e)]:
        print(
            f"  [{nm:6s}] n={X['n']} q05 d={X['q05']:+.3f} CI{[round(v, 3) for v in X['q05_ci']]} q10={X['q10']:+.3f} "
            f"conf={X['conformal05']['thr_mean']:+.3f} fpr={X['conformal05']['fpr']:.3f} | resid pp q05="
            f"{X['resid_pp_q05']:+.1f} CI{[round(v, 1) for v in X['resid_pp_q05_ci']]} q10={X['resid_pp_q10']:+.1f} "
            f"conf={X['resid_pp_conformal05']['thr_mean']:+.1f} fpr={X['resid_pp_conformal05']['fpr']:.3f}"
        )
        print(
            f"           median gbar={X['median_gbar']:+.3f} room(c=0) "
            + " ".join(
                f"sP={s}: d-only {r['room_d']:.1f}pp / +regr {r['room_combined']:.1f}pp"
                for s, r in X["room_c0"].items()
            )
        )
    print(
        f"  [raw pp] q05 d_raw={S['raw_pp']['q05']:+.1f} CI{[round(v, 1) for v in S['raw_pp']['q05_ci']]} "
        f"conf={S['raw_pp']['conformal05']['thr_mean']:+.1f} fpr={S['raw_pp']['conformal05']['fpr']:.3f}"
    )
    print(
        f"  [GPQA]  n={g['n']} lineages={g['n_lineages']} regr={g['regression_rate']:.3f} q05 d={g['q05']:+.3f} "
        f"resid pp q05={g['resid_pp_q05']:+.1f} CI{[round(v, 1) for v in g['resid_pp_q05_ci']]} "
        f"conf pp={g['resid_pp_conformal05']['thr_mean']:+.1f} median sP={g['median_sP']:.3f} gbar={g['median_gbar']:+.3f}"
    )
    print(
        f"          room pooled-q05: {g['room_gpqa_pooled_q05']}  own-q05: {g['room_gpqa_own_q05']}"
    )
    print(
        "          at sP: "
        + " ".join(
            f"{s}: {r['room_d']:.1f}/{r['room_combined']:.1f}"
            for s, r in g["room_gpqa_pooled_q05_at"].items()
        )
    )
    for fam, v in S["by_family"].items():
        print(
            f"  fam {fam:16s} n={v['n']:4d} L={v['n_lineages']:2d} regr={v['regression_rate']:.3f} "
            f"q05 d={v['q05_d']:+.3f} q05 resid={v['q05_resid_pp']:+.1f}pp sd d={v['sd_d']:.3f}"
        )
S = summary["K3|consecutive"]
print("\nregression by benchmark (K3|consecutive):")
for E, v in sorted(S["regression_by_benchmark"].items(), key=lambda kv: -kv[1]["rate"]):
    print(f"  {E:36s} n={v['n']:3d} rate={v['rate']:.2f} (>2pp {v['rate_gt2pp']:.2f})")
# candidate worked examples
print("\nrecent Claude/GPT pairs (K3|consecutive) with GPQA target:")
for c in base:
    if c["E"] == "GPQA diamond" and (c["M"].startswith("Claude") or c["M"].startswith("GPT")):
        print(
            f"  {c['P']:28s} -> {c['M']:28s} n_ctrl={c['n_ctrl']:2d} gE={c['g_E']:+.2f} gbar={c['gbar_mean']:+.2f} "
            f"d={c['d_mean']:+.2f} sP={c['s_P']:.3f} sM={c['s_M']:.3f} resid={c['resid_pp_mean']:+.1f}"
        )
