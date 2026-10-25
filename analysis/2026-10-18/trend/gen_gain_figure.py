"""Figure + matched D1 comparison for the generation-gain backtest.

Usage: python3 -I gen_gain_figure.py <results_dir> <d1_cases_csv>
"""

import csv
import json
import math
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RES = Path(sys.argv[1])
D1 = Path(sys.argv[2])
VAR = "K3|consecutive"
cases = [
    r
    for r in csv.DictReader(open(RES / "gen_gain_cases.csv", encoding="utf-8"))
    if r["variant"] == VAR
]
for c in cases:
    for k in ("s_P", "s_M", "g_E", "gbar_mean", "d_mean", "resid_pp_mean", "chance", "pred_mean"):
        c[k] = float(c[k])
summ = json.load(open(RES / "gen_gain_summary.json"))
S = summ[VAR]
q05 = S["mean"]["q05"]

# ---------------------------------------------------------------- matched D1 vs gen-gain on GPQA (same target models)
d1 = {r["model"]: float(r["resid"]) for r in csv.DictReader(open(D1, encoding="utf-8"))}
gp = {c["M"]: c["resid_pp_mean"] for c in cases if c["E"] == "GPQA diamond"}
common = sorted(set(d1) & set(gp))
a = np.array([d1[m] for m in common])
b = np.array([gp[m] for m in common])
matched = dict(
    n=len(common),
    d1_resid_q05=float(np.quantile(a, 0.05)),
    gen_resid_q05=float(np.quantile(b, 0.05)),
    d1_resid_sd=float(a.std(ddof=1)),
    gen_resid_sd=float(b.std(ddof=1)),
    d1_mae=float(np.abs(a).mean()),
    gen_mae=float(np.abs(b).mean()),
    d1_q10=float(np.quantile(a, 0.10)),
    gen_q10=float(np.quantile(b, 0.10)),
)
print("matched GPQA comparison:", matched)
summ["matched_gpqa_vs_d1"] = matched
json.dump(summ, open(RES / "gen_gain_summary.json", "w"), indent=1, default=float)

# ---------------------------------------------------------------- worked example
EX_P, EX_M, EX_E = "Claude Opus 4.5", "Claude Opus 4.6", "GPQA diamond"
ex = next(c for c in cases if c["P"] == EX_P and c["M"] == EX_M and c["E"] == EX_E)
ctrl_rows = {c["E"]: c for c in cases if c["P"] == EX_P and c["M"] == EX_M}
ctrl = ex["controls"].split(";")
# gain on each control = its g_E as a target in the same pair (same definition)
gains = []
for B in ctrl:
    if B in ctrl_rows:
        gains.append((B, ctrl_rows[B]["g_E"]))
gains.sort(key=lambda t: t[1])


def ell(s, c):
    p = min(max((s - c) / (1 - c), 0.01), 0.99)
    return math.log(p / (1 - p))


def ell_inv(z, c):
    return c + (1 - c) / (1 + math.exp(-z))


c0 = ex["chance"]
pred_pp = 100 * ell_inv(ell(ex["s_P"], c0) + ex["gbar_mean"], c0)
flag_pp = 100 * ell_inv(ell(ex["s_P"], c0) + ex["gbar_mean"] + q05, c0)

BLUE, ORANGE, INK, MUTED, GRID, RED = (
    "#2a78d6",
    "#eb6834",
    "#0b0b0b",
    "#52514e",
    "#e4e3df",
    "#c0392b",
)
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
    }
)
fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(13, 6.2), dpi=150, gridspec_kw=dict(width_ratios=[1.05, 1])
)

# left: worked example
ys = np.arange(len(gains))
ax1.axvspan(-3, ex["gbar_mean"] + q05, color=RED, alpha=0.08, lw=0)
ax1.axvline(0, color=MUTED, lw=0.8)
ax1.axvline(ex["gbar_mean"], color=BLUE, lw=1.5, ls="--")
ax1.axvline(ex["gbar_mean"] + q05, color=RED, lw=1.5)
ax1.scatter(
    [g for _, g in gains],
    ys,
    s=36,
    color=BLUE,
    zorder=3,
    edgecolor="white",
    lw=1,
    label="control evals",
)
ax1.set_yticks(ys)
ax1.set_yticklabels(
    [B.replace("-Private", "").replace("FrontierMath", "FrontierMath") for B, _ in gains],
    fontsize=7.5,
)
yt = len(gains) + 0.8
ax1.scatter([ex["g_E"]], [yt], s=90, marker="D", color=ORANGE, zorder=4, edgecolor="white", lw=1)
ax1.text(
    ex["g_E"] + 0.08,
    yt,
    f"GPQA Diamond (target): {100 * ex['s_P']:.1f}% → {100 * ex['s_M']:.1f}%",
    va="center",
    fontsize=8.5,
    color=INK,
)
ax1.set_ylim(-3.6, yt + 1.6)
lo = min(min(g for _, g in gains), ex["gbar_mean"] + q05) - 0.4
hi = max(max(g for _, g in gains), ex["g_E"]) + 0.5
ax1.set_xlim(lo - 0.3, hi + 1.3)
ax1.text(
    ex["gbar_mean"] + 0.04,
    yt + 1.15,
    f"average control gain\n{ex['gbar_mean']:+.2f}",
    color=BLUE,
    fontsize=8,
    va="center",
)
ax1.text(
    ex["gbar_mean"] + q05 - 0.04,
    yt + 1.15,
    f"flag line\n(avg − {-q05:.2f})",
    color=RED,
    fontsize=8,
    va="center",
    ha="right",
)
ax1.set_xlabel("Gain over predecessor (logit of chance-corrected score)")
ax1.set_title(
    f"Worked example: {EX_P} → {EX_M}\nDots = gains on the other benchmarks both models took;\n"
    f"the target is flagged if its gain lands in the red zone",
    fontsize=10,
    loc="left",
)
ax1.text(
    0.98,
    0.03,
    f"On GPQA this means: consistent-gain prediction {pred_pp:.1f}%,\nflagged below {flag_pp:.1f}% "
    f"(regression rule: below {100 * ex['s_P']:.1f}%). Actual {100 * ex['s_M']:.1f}% → not flagged.",
    transform=ax1.transAxes,
    fontsize=8,
    color=INK,
    va="bottom",
    ha="right",
    bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=GRID),
)
ax1.spines[["top", "right"]].set_visible(False)
ax1.grid(axis="x", color=GRID, lw=0.6)
ax1.set_axisbelow(True)

# right: honest d distribution
d = np.array([c["d_mean"] for c in cases])
ax2.hist(np.clip(d, -3, 3), bins=np.arange(-3, 3.01, 0.15), color="#9aa7b4", edgecolor="white")
ax2.axvline(0, color=MUTED, lw=0.8)
ax2.axvline(q05, color=RED, lw=2)
ax2.text(
    q05 - 0.06,
    ax2.get_ylim()[1] * 0.95,
    f"5% false-alarm\nthreshold {q05:+.2f}",
    color=RED,
    ha="right",
    va="top",
    fontsize=8.5,
)
ax2.set_xlabel("Target gain minus average control gain, d (logit units; clipped at ±3)")
ax2.set_ylabel("honest (model, predecessor, benchmark) cases")
n = S["mean"]["n"]
ax2.set_title(
    f"How far honest models' gains stray from their other benchmarks\n"
    f"{n} cases, {S['mean']['n_pairs']} model pairs, {S['mean']['n_lineages']} lab lines, "
    f"{S['mean']['n_bench']} benchmarks (Epoch AI data)",
    fontsize=10,
    loc="left",
)
ax2.spines[["top", "right"]].set_visible(False)

# inset: room in points
ins = ax2.inset_axes([0.69, 0.40, 0.29, 0.42])
ins.set_facecolor("white")
labels = [
    "Gen-gain, GPQA",
    "Gen-gain, all benchmarks",
    "Year-trend (fair 5%), GPQA",
    "Year-trend D1 band edge, GPQA",
]
vals = [-S["gpqa"]["resid_pp_q05"], -S["mean"]["resid_pp_q05"], 11.8, 19.7]
cols = [ORANGE, ORANGE, "#9aa7b4", "#9aa7b4"]
yy = np.arange(len(vals))[::-1]
ins.barh(yy, vals, color=cols, height=0.62)
for y_, v in zip(yy, vals, strict=True):
    ins.text(v + 0.4, y_, f"{v:.1f}", va="center", fontsize=7.5, color=INK)
for y_, l in zip(yy, labels, strict=True):
    ins.text(0, y_ + 0.36, l, fontsize=7, color=INK, va="bottom")
ins.set_yticks([])
ins.set_ylim(-0.5, len(vals) - 0.1)
ins.set_xlim(0, 25)
ins.tick_params(axis="x", labelsize=7)
ins.set_title(
    "Room to sandbag unflagged\nat 5% false alarms (accuracy\npoints below prediction)",
    fontsize=7.5,
    loc="left",
)
ins.text(
    0,
    -1.5,
    f"Same {matched['n']} GPQA models:\ngen-gain {-matched['gen_resid_q05']:.1f} vs year-trend {-matched['d1_resid_q05']:.1f}",
    fontsize=6.8,
    color=MUTED,
    transform=ins.transData,
)
ins.spines[["top", "right"]].set_visible(False)

fig.tight_layout()
fig.savefig(RES / "gen_gain_backtest.png")
print(
    "example:",
    ex["P"],
    "->",
    ex["M"],
    "n_ctrl",
    ex["n_ctrl"],
    "gE",
    ex["g_E"],
    "gbar",
    ex["gbar_mean"],
    "pred",
    pred_pp,
    "flag",
    flag_pp,
    "n_dots",
    len(gains),
)
