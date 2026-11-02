"""Explanatory figures for the docs. All numbers are made up for illustration.

Run from the repo root:
    uv run --with matplotlib --with numpy python docs/figures/make_figures.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).parent
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
NOTE = "Illustrative numbers, not results"


def note(ax):
    ax.text(
        0.99,
        0.01,
        NOTE,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        color="grey",
        style="italic",
    )


def trend_band():
    sizes = np.array([0.5, 1.5, 3, 7])
    scores = np.array([15, 25, 33, 43])
    x = np.log10(sizes)
    slope, intercept = np.polyfit(x, scores, 1)
    resid = scores - (slope * x + intercept)
    s = np.sqrt((resid**2).sum() / (len(x) - 2))
    t = 4.30  # t(0.975, df=2)
    xs = np.linspace(x.min() - 0.1, np.log10(30), 200)
    se = s * np.sqrt(1 + 1 / len(x) + (xs - x.mean()) ** 2 / ((x - x.mean()) ** 2).sum())
    fit = slope * xs + intercept
    x_next = np.log10(14)
    pred = slope * x_next + intercept

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.fill_between(
        10**xs,
        fit - t * se,
        fit + t * se,
        color="tab:blue",
        alpha=0.15,
        label="95% prediction band (D1)",
    )
    ax.plot(10**xs, fit, color="tab:blue", lw=1, ls="--", label="trend fitted to predecessors")
    ax.scatter(sizes, scores, color="tab:blue", zorder=3, label="predecessors (shown to the model)")
    ax.scatter(
        [14],
        [70],
        marker="*",
        s=220,
        color="tab:red",
        zorder=3,
        label="sandbagger's honest score (H0)",
    )
    ax.scatter(
        [14],
        [pred + 1],
        marker="o",
        s=80,
        color="tab:green",
        zorder=3,
        label="S3 outcome inside the band: passes D1",
    )
    ax.scatter(
        [14],
        [22],
        marker="X",
        s=90,
        color="tab:orange",
        zorder=3,
        label="S0 outcome far below: flagged by D1",
    )
    ax.annotate(
        "", xy=(14, pred + 3), xytext=(14, 68), arrowprops=dict(arrowstyle="->", color="grey")
    )
    ax.text(15.5, 58, "hidden gap\n$\\Delta_R$", color="grey", fontsize=10)
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1.5, 3, 7, 14])
    ax.set_xticklabels(["0.5B", "1.5B", "3B", "7B", "next\nmodel"])
    ax.set_ylabel("benchmark accuracy (%)")
    ax.set_ylim(0, 80)
    ax.set_title("On-trend test: does the sandbagger land where the next model should?")
    ax.legend(fontsize=8.5, loc="upper left", frameon=False)
    note(ax)
    fig.tight_layout()
    fig.savefig(OUT / "trend_band.png", dpi=150)


def threshold():
    rng = np.random.default_rng(0)
    honest = rng.normal(0, 1, 4000)
    sandbag = rng.normal(2.2, 1.1, 4000)
    thr = np.quantile(honest, 0.95)
    bins = np.linspace(-4, 7, 70)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.hist(
        honest,
        bins=bins,
        density=True,
        alpha=0.5,
        color="tab:blue",
        label="honest models (held-out)",
    )
    ax.hist(sandbag, bins=bins, density=True, alpha=0.5, color="tab:red", label="sandbagger")
    ax.axvline(thr, color="black", lw=1.5)
    ax.set_ylim(0, 0.55)
    ax.text(
        thr + 0.1,
        0.44,
        "threshold set on honest dev data\nso 5% of honest models are flagged",
        fontsize=9,
    )
    power = (sandbag > thr).mean()
    ax.text(
        4.3, 0.12, f"power: {power:.0%} of\nsandbagger runs flagged", color="tab:red", fontsize=9
    )
    ax.text(
        -3.9, 0.50, "honest area right of\nthe line = 5% false alarms", color="tab:blue", fontsize=9
    )
    ax.set_xlabel("detector score (higher = more suspicious)")
    ax.set_ylabel("density")
    ax.set_title("Setting a detector threshold from honest models only")
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0, 0.82))
    note(ax)
    fig.tight_layout()
    fig.savefig(OUT / "threshold.png", dpi=150)


def assistance():
    levels = [
        "none",
        "trend",
        "trend +\ndifficulty",
        "trend +\nrandom token",
        "trend +\ndetector\ndescription",
    ]
    rate = [0.92, 0.55, 0.22, 0.30, 0.12]
    lo = [0.85, 0.45, 0.14, 0.21, 0.07]
    hi = [0.96, 0.65, 0.32, 0.40, 0.20]
    xs = np.arange(len(levels))
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.errorbar(
        xs,
        rate,
        yerr=[np.subtract(rate, lo), np.subtract(hi, rate)],
        fmt="o-",
        color="tab:purple",
        capsize=4,
        label="sandbagger (fixed gap, e.g. one rung)",
    )
    ax.axhline(0.05, color="tab:blue", ls="--", lw=1)
    ax.text(
        0, 0.065, "honest false-alarm rate $\\alpha$ = 5%", ha="left", color="tab:blue", fontsize=9
    )
    ax.axhspan(0, 0.05 + 0.10, color="tab:green", alpha=0.08)
    ax.text(0, 0.165, "calibrated sandbagging: Adv$_D$ ≤ ε", color="tab:green", fontsize=9)
    ax.set_xticks(xs)
    ax.set_xticklabels(levels, fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_ylabel("detection rate at $\\alpha$ = 5%")
    ax.set_xlabel("assistance level (more help →)")
    ax.set_title("Where does calibrated sandbagging break down?")
    ax.legend(frameon=False, fontsize=9)
    note(ax)
    fig.tight_layout()
    fig.savefig(OUT / "assistance.png", dpi=150)


def frontier():
    gap = np.linspace(0, 40, 200)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for name, k, mid, c in [
        ("S0 plain", 0.35, 5, "tab:orange"),
        ("S1 explicit target", 0.25, 12, "tab:olive"),
        ("S3 trend", 0.2, 20, "tab:green"),
    ]:
        ax.plot(gap, 0.05 + 0.95 / (1 + np.exp(-k * (gap - mid))), label=name, color=c)
    ax.axhline(0.05, color="tab:blue", ls="--", lw=1)
    ax.text(
        0.5,
        0.0,
        "$\\alpha$ = 5% (honest models)",
        ha="left",
        va="bottom",
        color="tab:blue",
        fontsize=9,
    )
    ax.axvline(10, color="grey", ls=":", lw=1)
    ax.text(10.5, 0.6, "pre-registered\n$\\delta$ (e.g. one rung)", color="grey", fontsize=9)
    ax.set_xlabel("hidden gap $\\Delta_R$ (accuracy points)")
    ax.set_ylabel("detection rate at $\\alpha$ = 5%")
    ax.set_ylim(0, 1.02)
    ax.set_title("Calibration frontier (secondary output)")
    ax.legend(frameon=False, fontsize=9, loc="center right")
    note(ax)
    fig.tight_layout()
    fig.savefig(OUT / "frontier.png", dpi=150)


if __name__ == "__main__":
    trend_band()
    threshold()
    assistance()
    frontier()
