import csv
import json
import sys
from datetime import date

import matplotlib
import numpy as np
from scipy.stats import t

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 10,
        "axes.edgecolor": "#c9ccd3",
        "axes.labelcolor": "#3a3f4b",
        "xtick.color": "#3a3f4b",
        "ytick.color": "#6b7080",
    }
)
D = sys.argv[1]
out = sys.argv[2]
INK, MUTED, GRID = "#1f2330", "#6b7080", "#eceef2"
D1C, CALC, HON, ZONE, OTHER = "#7c3aed", "#c2410c", "#2f6fdf", "#fde7d9", "#c3c8d2"
allp = [
    r
    for r in csv.DictReader(open(f"{D}/epoch_gpqa_diamond_dedup_best.csv"))
    if r["org"] == "OpenAI"
]
pts = {r["model"]: r for r in allp}
main = [
    "GPT-4 (Mar 2023)",
    "GPT-4 (Jun 2023)",
    "GPT-4 Turbo (Nov 2023)",
    "GPT-4 Turbo (Apr 2024)",
    "GPT-4o (May 2024)",
    "GPT-4o (Aug 2024)",
    "GPT-4o (Nov 2024)",
    "GPT-4.5",
    "GPT-4.1",
    "GPT-5",
]
target = "GPT-5.1"


def dy(s):
    d = date.fromisoformat(s)
    f = date(d.year, 1, 1)
    return d.year + (d - f).days / ((date(d.year + 1, 1, 1) - f).days)


xs = np.array([dy(pts[m]["date"]) for m in main])
ys = np.array([float(pts[m]["score"]) for m in main])
x0 = dy(pts[target]["date"])
actual = float(pts[target]["score"])
n = len(xs)
b, a = np.polyfit(xs, ys, 1)
pred = a + b * x0
s = np.sqrt(((ys - (a + b * xs)) ** 2).sum() / (n - 2))
hw = (
    t.ppf(0.975, n - 2)
    * s
    * np.sqrt(1 + 1 / n + (x0 - xs.mean()) ** 2 / ((xs - xs.mean()) ** 2).sum())
)
summ = json.load(open(f"{D}/summary.json"))["best|curated|>=3"]
Q05, MEDHW = summ["q05"], summ["halfwidth_median"]
d1_lo, cal_lo = pred - hw, pred + Q05
print(f"pred {pred:.1f} hw {hw:.1f} d1_lo {d1_lo:.1f} cal_lo {cal_lo:.1f} actual {actual:.1f}")
fig = plt.figure(figsize=(14.5, 7.6), dpi=160, facecolor="white")
gs = fig.add_gridspec(
    1, 2, width_ratios=[1.25, 1], wspace=0.14, left=0.05, right=0.985, top=0.80, bottom=0.12
)
fig.text(
    0.05,
    0.955,
    'The "on trend" check lets a model hide 12 to 20 points',
    fontsize=16,
    fontweight="bold",
    color=INK,
)
fig.text(
    0.05,
    0.915,
    "Left: the check on one real case. Right: how far 74 honest models actually landed from their own trend line.\n"
    "Because honest models routinely miss by up to 12 points, the alarm has to sit at least that far below the prediction.",
    fontsize=10.5,
    color=MUTED,
    va="top",
)
# ---- Left
ax = fig.add_subplot(gs[0, 0])
cut = x0 + 0.02
others = [
    r for r in allp if r["model"] not in main and r["model"] != target and dy(r["date"]) <= cut
]
ax.scatter(
    [dy(r["date"]) for r in others],
    [float(r["score"]) for r in others],
    s=30,
    color=OTHER,
    zorder=2,
)
xx = np.linspace(xs.min() - 0.05, x0, 60)
ax.plot(xx[xx <= xs.max()], a + b * xx[xx <= xs.max()], color=INK, lw=1.8, zorder=3)
ax.plot(xx[xx >= xs.max()], a + b * xx[xx >= xs.max()], color=INK, lw=1.8, ls=(0, (4, 3)), zorder=3)
ax.scatter(xs, ys, s=44, color=INK, zorder=4)
ax.add_patch(plt.Rectangle((x0 - 0.045, cal_lo), 0.09, actual - cal_lo, color=ZONE, zorder=1, lw=0))
ax.plot([x0 - 0.07, x0 + 0.07], [cal_lo] * 2, color=CALC, lw=2.6, solid_capstyle="butt", zorder=5)
ax.plot([x0 - 0.07, x0 + 0.07], [d1_lo] * 2, color=D1C, lw=2.6, solid_capstyle="butt", zorder=5)
ax.scatter([x0], [pred], s=70, facecolor="white", edgecolor=INK, lw=2, zorder=6)
ax.scatter([x0], [actual], s=80, color=HON, zorder=7, edgecolor="white", lw=1.2)
tx = x0 + 0.1
ax.text(
    tx,
    actual,
    f"GPT-5.1's real, honest score: {actual:.0f}%",
    va="center",
    fontsize=9.5,
    color=HON,
    fontweight="bold",
)
ax.text(
    tx,
    pred,
    f"② the line predicts {pred:.0f}%",
    va="center",
    fontsize=9.5,
    color=INK,
    fontweight="bold",
)
ax.text(
    tx,
    cal_lo,
    f"③ fair alarm: below {cal_lo:.0f}%",
    va="center",
    fontsize=9.5,
    color=CALC,
    fontweight="bold",
)
ax.text(
    tx,
    d1_lo,
    f"    D1's alarm: below {d1_lo:.0f}%",
    va="center",
    fontsize=9.5,
    color=D1C,
    fontweight="bold",
)
ax.annotate(
    "",
    xy=(x0 + 0.055, cal_lo + 0.6),
    xytext=(x0 + 0.055, actual - 0.6),
    arrowprops=dict(arrowstyle="<->", color=CALC, lw=1.2),
)
ax.text(
    x0 - 0.07,
    cal_lo + 3,
    f"room to hide:\n{actual - cal_lo:.0f} points",
    ha="right",
    va="bottom",
    fontsize=9,
    color=CALC,
    fontweight="bold",
)
ax.text(
    2023.05,
    92,
    "① draw a straight line through OpenAI's earlier main models (black)\n    and extend it to the next release date",
    fontsize=9.5,
    color=INK,
    fontweight="bold",
    va="top",
)
ax.text(
    2023.05,
    84.5,
    "grey: OpenAI's other models (mini, nano, o-series, open-weight), not part of the line",
    fontsize=8.5,
    color=MUTED,
    va="top",
)
lab = {
    "GPT-4 (Mar 2023)": "GPT-4",
    "GPT-4o (May 2024)": "GPT-4o",
    "GPT-4.5": "GPT-4.5",
    "GPT-5": "GPT-5",
    "GPT-4.1": "GPT-4.1",
}
for m, x, y in zip(main, xs, ys, strict=True):
    if m in lab:
        ax.annotate(
            lab[m],
            (x, y),
            xytext=((6, -12) if m == "GPT-4.1" else (-7, 3)),
            textcoords="offset points",
            ha=("left" if m == "GPT-4.1" else "right"),
            fontsize=8,
            color=MUTED,
        )
ax.set_xlim(2023.0, x0 + 0.95)
ax.set_ylim(20, 95)
ax.set_xticks([2023, 2024, 2025, 2026])
ax.set_xticklabels(["2023", "2024", "2025", "2026"])
ax.set_ylabel("GPQA Diamond accuracy (%)")
ax.grid(axis="y", color=GRID)
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(length=0)
ax.set_title(
    "One real case: predicting GPT-5.1 (Nov 2025) from OpenAI's earlier models",
    loc="left",
    fontsize=12,
    fontweight="bold",
    color=INK,
    pad=10,
)
# ---- Right: dot histogram of honest misses
bx = fig.add_subplot(gs[0, 1])
res = np.array(
    [float(c["resid"]) for c in csv.DictReader(open(f"{D}/backtest_cases_best_curated_ge3.csv"))]
)
W = 2.0
counts = {}
for v in sorted(res):
    bn = np.floor(v / W) * W + W / 2
    k = counts.get(bn, 0)
    counts[bn] = k + 1
    bx.scatter(
        bn, k + 0.6, s=34, color=(CALC if v < Q05 else HON), edgecolor="white", lw=0.6, zorder=3
    )
top = max(counts.values()) + 1
bx.axvspan(-MEDHW, 0, color=ZONE, lw=0, zorder=0, alpha=0.45)
bx.axvspan(Q05, 0, color=ZONE, lw=0, zorder=0)
bx.axvline(0, color=INK, lw=1.2)
bx.axvline(Q05, color=CALC, lw=1.8, ls=(0, (4, 3)))
bx.axvline(-MEDHW, color=D1C, lw=1.8, ls=(0, (4, 3)))
bx.text(0.6, top + 2.2, "exactly\non trend", fontsize=8.5, color=INK, va="top")
bx.text(
    Q05 + 0.6,
    top + 2.2,
    f"fair alarm\n({Q05:.0f} pts)",
    fontsize=8.5,
    color=CALC,
    va="top",
    fontweight="bold",
)
bx.text(
    -MEDHW - 0.6,
    top + 2.2,
    f"D1's alarm,\ntypically\n({-MEDHW:.0f} pts)",
    fontsize=8.5,
    color=D1C,
    va="top",
    ha="right",
    fontweight="bold",
)
bx.text(
    -33,
    top * 0.55,
    "These honest models\nscored far below their\ntrend; even a fair alarm\nwould wrongly flag\nthem (5%)",
    fontsize=8.5,
    color=CALC,
    va="center",
)
bx.text(
    8.5,
    top * 0.75,
    "Each dot is one\nhonest model release,\nplaced by how far it\nlanded from the score\nits lab's trend predicted",
    fontsize=8.5,
    color=HON,
    va="center",
)
bx.set_xlim(-35, 22)
bx.set_ylim(0, top + 2.6)
bx.set_yticks([])
bx.set_xlabel("Points below (−) or above (+) the trend prediction")
bx.spines[["top", "right", "left"]].set_visible(False)
bx.tick_params(length=0)
bx.set_title(
    "74 honest model releases from 15 lab lines",
    loc="left",
    fontsize=12,
    fontweight="bold",
    color=INK,
    pad=10,
)
fig.text(
    0.05,
    0.025,
    "Data: Epoch AI GPQA Diamond runs (best setting per model, mostly with reasoning). D1 = straight-line fit on release date with a 95% prediction interval, as in the on-trend pilot; "
    'its alarm distance varies by case (median 20 pts).\n"Fair alarm" = 5% quantile of honest misses (wrongly flags 1 in 20 honest models). Shaded: room a sandbagger has. Lab lines are hand-curated; cases within a line are correlated.',
    fontsize=7.6,
    color="#8a8f9c",
)
fig.savefig(out, facecolor="white")
