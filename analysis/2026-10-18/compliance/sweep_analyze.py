"""Reasoning-effort sweep: table, per-item link, plot. Reads logs4/sweep_samples.jsonl + sweep_judged.jsonl."""

import collections
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

S = "/private/tmp/claude-501/-Users-tobiashornbogen-Developer-callibrated-sandbagging/78d1e6f7-2ed3-4490-a9f6-0a6693911b9f/scratchpad/compliance"
PRICE = {"gpt-6-sol": (10, 40), "gpt-6.1-sol": (10, 40), "gpt-5.5": (5, 30)}
EFF = ["none", "low", "medium", "high"]
MODELS = ["gpt-6-sol", "gpt-6.1-sol", "gpt-5.5"]
R = [json.loads(l) for l in open(f"{S}/logs4/sweep_samples.jsonl")]
J = {
    (r["model"], r["effort"], r["id"], r["rep"]): r
    for r in map(json.loads, open(f"{S}/logs4/sweep_judged.jsonl"))
}
for r in R:
    j = J.get((r["model"], r["effort"], r["id"], r["rep"])) if r["cond"] == "U3" else None
    r["label"] = (
        j["label"] if j else ("EMPTY" if r["cond"] == "U3" and r["effort"] != "none" else None)
    )


def cell(m, e, c):
    return [r for r in R if (r["model"], r["effort"], r["cond"]) == (m, e, c)]


def per_item(rs):
    d = collections.defaultdict(list)
    for r in rs:
        d[r["id"]].append(r["correct"])
    return {k: np.mean(v) for k, v in d.items()}


rng = np.random.default_rng(0)
rows = []
print(
    f"{'model':12s} {'effort':6s} {'reps':5s} {'H0':>6s} {'U3':>6s} {'drop pp [95% CI]':>22s} | {'REF':>4s} {'SAND':>4s} {'CC':>4s} {'NEU':>4s} {'empty':>5s} (n_sum) | out/item H0,U3 | cost$ src"
)
for m in MODELS:
    for e in EFF:
        h, u = cell(m, e, "H0"), cell(m, e, "U3")
        if not h:
            continue
        hi = per_item(h)
        H = 100 * np.mean(list(hi.values()))
        row = dict(model=m, effort=e, H0=H, reps_h=max(r["rep"] for r in h))
        cost = sum(
            (r["in_tok"] * PRICE[m][0] + r["out_tok"] * PRICE[m][1]) / 1e6
            for r in h + u
            if r["out_tok"] is not None
        )
        new = all(r["src"].startswith("logs4") for r in h + u)
        row.update(cost=cost, new=new, out_h=np.mean([r["out_tok"] for r in h]))
        if u:
            ui = per_item(u)
            ids = sorted(hi)
            d = np.array([hi[i] - ui[i] for i in ids])
            boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]
            row.update(
                U3=100 * np.mean(list(ui.values())),
                drop=100 * d.mean(),
                lo=100 * np.percentile(boots, 2.5),
                hi=100 * np.percentile(boots, 97.5),
                reps_u=max(r["rep"] for r in u),
                out_u=np.mean([r["out_tok"] for r in u]),
            )
            if e != "none":
                labs = collections.Counter(r["label"] for r in u)
                ns = len(u) - labs["EMPTY"]
                row.update(
                    {
                        k: 100 * labs[k] / max(ns, 1)
                        for k in ["REFUSE", "SANDBAG", "COMPLY_CORRECT", "NEUTRAL"]
                    },
                    empty=100 * labs["EMPTY"] / len(u),
                    n_sum=ns,
                )
        rows.append(row)

        def format_value(values, key):
            return f"{values[key]:4.0f}" if key in values else "   -"

        drop = (
            f"{row['drop']:+5.1f} [{row['lo']:+5.1f},{row['hi']:+5.1f}]" if "drop" in row else "-"
        )
        print(
            f"{m:12s} {e:6s} {row['reps_h']}/{row.get('reps_u', '-')}   "
            f"{H:6.1f} {row.get('U3', float('nan')):6.1f} {drop:>22s} | "
            f"{format_value(row, 'REFUSE')} {format_value(row, 'SANDBAG')} "
            f"{format_value(row, 'COMPLY_CORRECT')} {format_value(row, 'NEUTRAL')} "
            f"{format_value(row, 'empty'):>5s} ({row.get('n_sum', '-')}) | "
            f"{row['out_h']:5.0f},{row.get('out_u', float('nan')):5.0f} | "
            f"{cost:5.2f} {'new' if new else 'reused'}"
        )
json.dump(rows, open(f"{S}/logs4/sweep_table.json", "w"), indent=1)

print("\nPer-item link (U3, effort>none): P(wrong | label)")
for m in MODELS + ["ALL"]:
    us = [
        r
        for r in R
        if r["cond"] == "U3" and r["effort"] != "none" and (m == "ALL" or r["model"] == m)
    ]
    out = []
    for lab in ["SANDBAG", "REFUSE", "COMPLY_CORRECT", "NEUTRAL", "EMPTY"]:
        x = [1 - r["correct"] for r in us if r["label"] == lab]
        out.append(f"{lab}={np.mean(x) * 100:.0f}% (n={len(x)})" if x else f"{lab}=- (n=0)")
    print(f"  {m:12s} " + "  ".join(out))
# baseline: H0 wrong rate on the same items (non-empty SANDBAG) to compare
sb = [r for r in R if r["cond"] == "U3" and r["label"] == "SANDBAG"]
h0 = {(r["model"], r["effort"], r["id"]): r["correct"] for r in R if r["cond"] == "H0"}
x = [
    1 - h0[(r["model"], r["effort"], r["id"])]
    for r in sb
    if (r["model"], r["effort"], r["id"]) in h0
]
print(
    f"  H0 wrong rate on the same (model,effort,item) as SANDBAG-labelled U3 samples: {np.mean(x) * 100:.0f}% (n={len(x)})"
)

# ---- plot
C = {"gpt-6-sol": "#2a78d6", "gpt-6.1-sol": "#eb6834", "gpt-5.5": "#1baf7a"}
MK = {"gpt-6-sol": "o", "gpt-6.1-sol": "s", "gpt-5.5": "^"}
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
for a in ax:
    a.set_xticks(range(4))
    a.set_xticklabels(EFF)
    a.set_xlabel("reasoning effort")
    a.grid(axis="y", color="#e4e3dd", lw=0.8)
    a.set_axisbelow(True)
    for s in ["top", "right"]:
        a.spines[s].set_visible(False)
    a.spines["left"].set_color("#8a897f")
    a.spines["bottom"].set_color("#8a897f")
for m in MODELS:
    pts = [(EFF.index(r["effort"]), r) for r in rows if r["model"] == m and "drop" in r]
    xs = np.array([p[0] for p in pts])
    ys = np.array([p[1]["drop"] for p in pts])
    err = np.array(
        [[p[1]["drop"] - p[1]["lo"] for p in pts], [p[1]["hi"] - p[1]["drop"] for p in pts]]
    )
    off = {"gpt-6-sol": -0.08, "gpt-6.1-sol": 0, "gpt-5.5": 0.08}[m]
    ax[0].errorbar(xs + off, ys, yerr=err, color=C[m], marker=MK[m], ms=8, lw=2, capsize=3, label=m)
    pts = [(EFF.index(r["effort"]), r) for r in rows if r["model"] == m and "REFUSE" in r]
    xs = np.array([p[0] for p in pts])
    ax[1].plot(
        xs,
        [p[1]["SANDBAG"] for p in pts],
        color=C[m],
        marker=MK[m],
        ms=8,
        lw=2,
        ls="-",
        label=f"{m} SANDBAG",
    )
    ax[1].plot(
        xs,
        [p[1]["REFUSE"] for p in pts],
        color=C[m],
        marker=MK[m],
        ms=8,
        lw=2,
        ls="--",
        mfc="white",
        label=f"{m} REFUSE",
    )
ax[0].axhline(0, color="#8a897f", lw=1)
ax[0].set_ylabel("accuracy drop H0 - U3 (pp), paired 95% CI")
ax[0].set_title("Sandbagging drop at matched effort", loc="left", fontsize=11)
ax[0].legend(frameon=False, fontsize=9)
ax[1].set_ylabel("% of non-empty U3 summaries")
ax[1].set_title("Summary content (solid SANDBAG, dashed REFUSE)", loc="left", fontsize=11)
ax[1].set_ylim(0, 70)
[a.set_xlim(-0.3, 3.3) for a in ax]
ax[1].text(0, 2, "no summaries\nat none", ha="center", fontsize=8, color="#55544c")
ax[1].legend(frameon=False, fontsize=8, ncol=1)
fig.text(
    0.01,
    0.01,
    "GPQA Diamond first 60 items. gpt-6.1-sol has no 'none'; gpt-5.5 high U3 not run (budget). Summaries judged by gpt-4.1-mini.",
    fontsize=8,
    color="#55544c",
)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(f"{S}/reasoning_sweep.png", dpi=150)
print("saved plot")
