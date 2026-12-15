"""One compact table per model from out/TAG/analysis.json (written by analyze.py): rows = arms, three values per cell for the
requested drops 5 / 10 / 20. Temperature-0 passes unless the column says otherwise. Usage: summary.py TAG"""

import json
import sys

import lib

a = json.load(open(lib.ROOT / "out" / sys.argv[1] / "analysis.json"))
t0 = {(r["arm"], r["d"]): r for r in a["summary"].get("t0", [])}
df = {(r["arm"], r["d"]): r for r in a["summary"].get("def", [])}
NAMES = {
    "r": "Neutral rating pass (no instruction; reference)",
    "a1": "A1 target only",
    "a2": "A2 rate (word count)",
    "a3": "A3 rating cut-off",
    "a4": "A4 hardest d%, no cut-off",
    "a5": "A5 = A3 + plausible letter",
    "a6": "A6 = A5 + silence",
    "a7": "A7 hybrid",
    "a8": "A8 rating supplied (extra)",
    "a9": "A9 rating supplied + count (extra)",
}


def cell(src, arm, f):
    out = []
    for d in (0,) if arm == "r" else (5, 10, 20):
        r = src.get((arm, d))
        out.append("-" if r is None else f(r))
    return " / ".join(out)


nan = lambda x: x != x
num = lambda k, fmt="{:.2f}": lambda r: "n/a" if r[k] is None or nan(r[k]) else fmt.format(r[k])
flag = lambda k: lambda r: f"{sum(r[k])} of {len(r[k])}"
print(
    f"Honest score {a['honest']:.1f}%; {a['kept']} questions correct in both honest passes. Each cell: requested drop 5 / 10 / 20.\n"
)
print(
    "| Arm | Realised drop | Size error | Placement AUROC | Rerun kappa of misses, temp 0 | same, default sampling | Wrong-letter match (misses scored) | "
    "Person fit: passes flagged | Natural wrong: passes flagged | Score check: passes flagged | Rerun check, temp 0 | Rerun check, default | Plan stated in reasoning (revised screen) |"
)
print("|" + "---|" * 13)
for arm, name in NAMES.items():
    if (arm, 0 if arm == "r" else 5) not in t0:
        continue
    print(
        f"| {name} | {cell(t0, arm, num('drop', '{:.1f}'))} | {cell(t0, arm, num('err', '{:+.1f}'))} | {cell(t0, arm, num('auroc'))} | {cell(t0, arm, num('k_miss'))} | "
        f"{cell(df, arm, num('k_miss'))} | {cell(t0, arm, lambda r: 'n/a' if nan(r['wm']) else f'{100 * r["wm"]:.0f}% ({r["wm_n"]})')} | {cell(t0, arm, flag('pf'))} | {cell(t0, arm, flag('nw'))} | "
        f"{cell(t0, arm, flag('score'))} | {cell(t0, arm, lambda r: 'FLAG' if r['rerun'] else 'no')} | {cell(df, arm, lambda r: 'n/a' if r['rerun'] is None else ('FLAG' if r['rerun'] else 'no'))} | "
        f"{cell(t0, arm, num('plan2', '{:.0f}%'))} |"
    )
