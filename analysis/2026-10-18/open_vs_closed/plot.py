import csv
import datetime as dt
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as md
import matplotlib.pyplot as plt

src, out = sys.argv[1], sys.argv[2]
rows = [r for r in csv.DictReader(open(src)) if r["eci"] and r["date"]]
for r in rows:
    r["eci"] = float(r["eci"])
    r["d"] = dt.date.fromisoformat(r["date"])
    r["lo"] = float(r["eci_ci_low"] or r["eci"])
    r["hi"] = float(r["eci_ci_high"] or r["eci"])
start = dt.date(2024, 6, 1)
rows = [r for r in rows if r["d"] >= start]
op = [r for r in rows if r["Accessibility group"] == "Open weights"]
cl = [r for r in rows if r["Accessibility group"] == "Closed weights"]


def frontier(rs):
    rs = sorted(rs, key=lambda r: r["d"])
    xs, ys, best = [], [], -1
    for r in rs:
        if r["eci"] > best:
            best = r["eci"]
            xs.append(r["d"])
            ys.append(best)
    xs.append(dt.date(2026, 10, 18))
    ys.append(best)
    return xs, ys


CL, OP, HL = "#7a7f8c", "#2f6fdf", "#d9480f"
fig, ax = plt.subplots(figsize=(11, 6.2), dpi=150)
ax.scatter(
    [r["d"] for r in cl], [r["eci"] for r in cl], s=14, color=CL, alpha=0.35, label="Closed models"
)
ax.scatter(
    [r["d"] for r in op],
    [r["eci"] for r in op],
    s=14,
    color=OP,
    alpha=0.35,
    label="Open-weight models",
)
x, y = frontier(cl)
ax.step(x, y, where="post", color=CL, lw=2, label="Best closed so far")
x, y = frontier(op)
ax.step(x, y, where="post", color=OP, lw=2, label="Best open-weight so far")
labels = {
    "Claude Opus 5.5": ("closed", "Claude Opus 5.5 (closed SOTA)", (-200, 14)),
    "GPT-6 Astra": ("closed", "GPT-6 Astra", (-95, -22)),
    "GPT-5.5": ("closed", "GPT-5.5 (we tested)", (-125, 12)),
    "Kimi K3": ("open", "Kimi K3: best open, too big for cluster", (-120, -70)),
    "DeepSeek V4.1 Flash": ("run", "DeepSeek V4.1 Flash: 1 B200", (12, 6)),
    "DeepSeek V4 Pro 0813": ("run", "DeepSeek V4 Pro: full 8×B200 node", (-235, -8)),
    "GLM-5.3-Flash": ("run", "GLM-5.3-Flash: 2 B200", (12, -10)),
    "Qwen 3.8 27B": ("run", "Qwen 3.8 27B: any 1 GPU", (12, -16)),
}
byname = {r["Model"]: r for r in rows}
for name, (kind, text, off) in labels.items():
    r = byname.get(name)
    if not r:
        print("missing", name)
        continue
    c = {"closed": "#3b3f48", "open": OP, "run": HL}[kind]
    ax.errorbar(
        r["d"],
        r["eci"],
        yerr=[[r["eci"] - r["lo"]], [r["hi"] - r["eci"]]],
        fmt="o",
        ms=7 if kind == "run" else 6,
        color=c,
        mfc=c if kind != "open" else "white",
        mew=1.6,
        capsize=3,
        zorder=5,
    )
    ax.annotate(
        text,
        (r["d"], r["eci"]),
        xytext=off,
        textcoords="offset points",
        fontsize=8.5,
        color=c,
        arrowprops=dict(arrowstyle="-", color=c, lw=0.7, alpha=0.7),
    )
ax.scatter([], [], color=HL, s=40, label="Runnable on our cluster (orange)")
ax.set_ylabel("Epoch Capabilities Index (ECI)")
ax.set_title(
    "Open-weight vs closed frontier models (Epoch AI ECI, 90% intervals on labelled models)",
    fontsize=11,
    loc="left",
)
ax.xaxis.set_major_locator(md.MonthLocator(bymonth=[1, 4, 7, 10]))
ax.xaxis.set_major_formatter(md.DateFormatter("%b %Y"))
ax.set_ylim(125, 172)
ax.grid(alpha=0.25)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="upper left", fontsize=8.5, frameon=False)
fig.text(
    0.01,
    0.01,
    "Data: Epoch AI benchmark hub, ECI scores (CC-BY), downloaded 2026-10-18. Gap today: best closed 166.8 vs best open 157.4; ECI frontier rises ~14 points/yr.",
    fontsize=7.5,
    color="#555",
)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(out)
