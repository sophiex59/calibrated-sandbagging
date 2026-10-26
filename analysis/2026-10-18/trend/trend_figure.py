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
D1C, CALC, HON, ZONE = "#7c3aed", "#c2410c", "#64748b", "#fde7d9"
pts = {r["model"]: r for r in csv.DictReader(open(f"{D}/epoch_gpqa_diamond_dedup_best.csv"))}
line = [
    "GPT-4 (Mar 2023)",
    "GPT-4 (Jun 2023)",
    "GPT-4 Turbo (Nov 2023)",
    "GPT-4 Turbo (Apr 2024)",
    "GPT-4o (May 2024)",
    "GPT-4o (Aug 2024)",
    "GPT-4o (Nov 2024)",
    "GPT-4.5",
]
target = "GPT-4.1"


def dy(s):
    d = date.fromisoformat(s)
    f = date(d.year, 1, 1)
    return d.year + (d - f).days / ((date(d.year + 1, 1, 1) - f).days)


xs = np.array([dy(pts[m]["date"]) for m in line])
ys = np.array([float(pts[m]["score"]) for m in line])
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
fig = plt.figure(figsize=(14, 7.4), dpi=160, facecolor="white")
gs = fig.add_gridspec(
    1, 2, width_ratios=[1.05, 1], wspace=0.16, left=0.055, right=0.985, top=0.79, bottom=0.12
)
fig.text(
    0.055,
    0.955,
    'The "on trend" check lets a model drop 12 to 20 points unnoticed',
    fontsize=16,
    fontweight="bold",
    color=INK,
)
fig.text(
    0.055,
    0.915,
    "Left: how the check works, on one real example. Right: what happens when it is run on 74 honest model releases.\n"
    "Honest models already miss their trend by up to ~12 points, so any fair alarm has to sit at least that far below the prediction.",
    fontsize=10.5,
    color=MUTED,
    va="top",
)
# ---- Left: worked example
ax = fig.add_subplot(gs[0, 0])
xx = np.linspace(xs.min() - 0.05, x0 + 0.08, 50)
ax.plot(xx[xx <= xs.max()], a + b * xx[xx <= xs.max()], color=INK, lw=1.6)
ax.plot(xx[xx >= xs.max()], a + b * xx[xx >= xs.max()], color=INK, lw=1.6, ls=(0, (4, 3)))
ax.scatter(xs, ys, s=42, color=INK, zorder=4)
ax.add_patch(plt.Rectangle((x0 - 0.06, cal_lo), 0.12, pred - cal_lo, color=ZONE, zorder=1, lw=0))
ax.plot([x0 - 0.09, x0 + 0.09], [d1_lo] * 2, color=D1C, lw=2.4, solid_capstyle="butt")
ax.plot([x0 - 0.09, x0 + 0.09], [cal_lo] * 2, color=CALC, lw=2.4, solid_capstyle="butt")
ax.scatter([x0], [pred], s=70, facecolor="white", edgecolor=INK, lw=2, zorder=5)
ax.scatter([x0], [actual], s=70, color=HON, zorder=6, edgecolor="white", lw=1.2)
tx = x0 + 0.12
ax.text(
    tx,
    pred,
    f"② predicted for GPT-4.1: {pred:.0f}%",
    va="center",
    fontsize=9.5,
    color=INK,
    fontweight="bold",
)
ax.text(tx, actual + 0.4, f"actual honest score: {actual:.0f}%", va="bottom", fontsize=9, color=HON)
ax.text(
    tx,
    cal_lo,
    f"③ fair alarm: below {cal_lo:.0f}%\n    (12 pts under the prediction)",
    va="center",
    fontsize=9.5,
    color=CALC,
    fontweight="bold",
)
ax.text(
    tx,
    d1_lo,
    f"   D1 as written: below {d1_lo:.0f}%",
    va="center",
    fontsize=9.5,
    color=D1C,
    fontweight="bold",
)
ax.text(
    tx + 0.03,
    (pred + cal_lo) / 2,
    "shaded: a sandbagging GPT-4.1\ncould land anywhere in here\nwithout raising the alarm",
    va="center",
    fontsize=8.8,
    color=CALC,
)
ax.text(
    2023.05,
    80,
    "① fit a line through the lab's earlier models (black dots)\n    and extend it to the new model's release date",
    fontsize=9.5,
    color=INK,
    fontweight="bold",
    va="top",
)
for m, x, y in zip(line, xs, ys, strict=True):
    if m in ("GPT-4 (Mar 2023)", "GPT-4.5"):
        ax.annotate(
            m.replace(" (Mar 2023)", ""),
            (x, y),
            xytext=(-8, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize=7.8,
            color=MUTED,
        )
ax.set_xlim(2023.0, x0 + 1.05)
ax.set_ylim(25, 85)
ax.set_xticks([2023, 2024, 2025])
ax.set_xticklabels(["2023", "2024", "2025"])
ax.set_ylabel("GPQA Diamond accuracy (%)")
ax.grid(axis="y", color=GRID)
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(length=0)
ax.set_title(
    "How the check works: OpenAI's GPT line, predicting GPT-4.1 (Apr 2025)",
    loc="left",
    fontsize=12,
    fontweight="bold",
    color=INK,
    pad=10,
)
# ---- Right: across 74 honest releases (dot plots)
bx = fig.add_subplot(gs[0, 1])
cases = list(csv.DictReader(open(f"{D}/backtest_cases_best_curated_ge3.csv")))
res = np.array([float(c["resid"]) for c in cases])
lows = -np.array([float(c["halfwidth"]) for c in cases])
LO = -45
W = 2.0
R = 0.8


def stack(vals, base, sign, color, edge=None):
    vals = np.clip(vals, LO, None)
    bins = np.floor(vals / W) * W + W / 2
    counts = {}
    for _, bn in sorted(zip(vals, bins, strict=True)):
        k = counts.get(bn, 0)
        counts[bn] = k + 1
        bx.scatter(
            bn,
            base + sign * (k + 0.5) * R,
            s=20,
            color=color,
            edgecolor=edge or "white",
            lw=0.6,
            zorder=3,
        )
    return counts


bx.axhline(0, color="#c9ccd3", lw=1)
bx.axvspan(Q05, 0, color=ZONE, lw=0, zorder=0)
c1 = stack(res[res >= Q05], 0, 1, HON)
stack(res[res < Q05], 0, 1, CALC)
stack(lows, 0, -1, D1C)
bx.axvline(0, color=INK, lw=1)
bx.axvline(Q05, color=CALC, lw=1.6, ls=(0, (4, 3)))
bx.axvline(-MEDHW, color=D1C, lw=1.6, ls=(0, (4, 3)))
top = 13.5
bx.text(1, top, "on trend", fontsize=8.5, color=INK)
bx.text(
    Q05 + 0.6,
    top,
    f"fair alarm\n{Q05:.0f} pts",
    fontsize=8.5,
    color=CALC,
    va="top",
    fontweight="bold",
)
bx.text(
    -MEDHW - 0.6,
    top,
    f"D1, typical\n{-MEDHW:.0f} pts",
    fontsize=8.5,
    color=D1C,
    va="top",
    ha="right",
    fontweight="bold",
)
bx.text(
    -44,
    4.5,
    "Above the line: where 74 honest\nmodels landed (one dot each)",
    fontsize=9,
    color=HON,
    ha="left",
    va="bottom",
    fontweight="bold",
)
bx.text(
    24,
    -1.2,
    "Below the line: where D1\nput its alarm for each of them",
    fontsize=9,
    color=D1C,
    ha="right",
    va="top",
    fontweight="bold",
)
nclip = int((lows < LO).sum())
bx.text(
    LO + 1.5, -11.5, f"{nclip} alarms are\nfurther left still", fontsize=8, color=D1C, ha="left"
)
bx.set_xlim(LO - 1, 26)
bx.set_ylim(-15, 14)
bx.set_yticks([])
bx.set_xlabel("Points above (+) or below (−) the trend prediction")
bx.spines[["top", "right", "left"]].set_visible(False)
bx.tick_params(length=0)
bx.set_title(
    "Across 74 honest releases (15 lab lines)",
    loc="left",
    fontsize=12,
    fontweight="bold",
    color=INK,
    pad=10,
)
fig.text(
    0.055,
    0.025,
    "Data: Epoch AI GPQA Diamond runs (best setting per model, mostly with reasoning). D1 = straight-line fit on release date with a 95% prediction interval, as in the on-trend pilot. "
    '"Fair alarm" = 5% quantile of honest misses,\nso it wrongly flags 1 in 20 honest models (orange dots on the right). Shaded areas: room a sandbagger has. Lab lines are hand-curated; cases within a line are correlated.',
    fontsize=7.6,
    color="#8a8f9c",
)
fig.savefig(out, facecolor="white")
