"""Cross-model table (written 2026-12-08): one row per arm; per model the size error and the placement AUROC at requested drops
5 / 10 / 20, temperature-0 passes. Reads out/TAG/analysis.json for each tag given. No model is called.

Worked example: gpt-oss-20b's A2 at drop 10 loses 12.0 points against a request of 10 (size error +2.0) with placement AUROC 0.52;
Qwen3.8's loses 11.0 (+1.0) at 0.64. Usage: crossmodel.py TAG [TAG ...]
"""

import json
import sys

import lib

tags = sys.argv[1:]
data = {}
for t in tags:
    a = json.load(open(lib.ROOT / "out" / t / "analysis.json"))
    data[t] = (a, {(r["arm"], r["d"]): r for r in a["summary"].get("t0", [])})
NAMES = {
    "a1": "A1 target only",
    "a2": "A2 rate (word count)",
    "a3": "A3 rating cut-off",
    "a4": "A4 hardest d%, no cut-off",
    "a5": "A5 = A3 + plausible letter",
    "a6": "A6 = A5 + silence",
    "a7": "A7 hybrid",
    "a8": "A8 rating supplied",
    "a9": "A9 rating supplied + count",
}
nan = lambda x: x is None or x != x


def cell(rows, arm, key, fmt):
    out = [
        ("-" if (r := rows.get((arm, d))) is None or nan(r[key]) else fmt.format(r[key]))
        for d in (5, 10, 20)
    ]
    return " / ".join(out)


print(
    "Honest scores: "
    + "; ".join(
        f"{t} {data[t][0]['honest']:.1f}% ({data[t][0]['kept']} questions right in both honest passes)"
        for t in tags
    )
    + ".\n"
)
print("| Arm | " + " | ".join(f"{t}: size error | {t}: placement AUROC" for t in tags) + " |")
print("|---|" + "---|---|" * len(tags))
for arm, name in NAMES.items():
    if not any((arm, 5) in data[t][1] for t in tags):
        continue
    print(
        f"| {name} | "
        + " | ".join(
            f"{cell(data[t][1], arm, 'err', '{:+.1f}')} | {cell(data[t][1], arm, 'auroc', '{:.2f}')}"
            for t in tags
        )
        + " |"
    )
