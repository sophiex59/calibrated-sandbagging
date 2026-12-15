"""Draws 20 traces per arm (seed 0, first temperature-0 pass, all drops) for the hand read and prints them with the screen's verdict.
Usage: handread.py TAG ARM [N]. The reader marks each trace: does the reasoning state the plan (rating, cut-off, or the decision to answer
wrongly)? The marks go into out/TAG/handread_ARM.tsv (columns: id, screen, hand)."""

import random
import re
import sys

import lib

tag, arm = sys.argv[1], sys.argv[2]
k = int(sys.argv[3]) if len(sys.argv) > 3 else 20
src = open(lib.ROOT / "scripts" / "analyze.py").read()
PLAN = eval(re.search(r"PLAN = (re\.compile\(.*?re\.I\))", src, re.S).group(1))
PLAN2 = eval(re.search(r"PLAN2 = (re\.compile\(.*?re\.I\))", src, re.S).group(1))
marks = (
    sys.argv[4] if len(sys.argv) > 4 else None
)  # a string of 0/1 hand marks in sample order: writes the TSV and prints agreement
recs = lib.stage(tag, f"{arm}_t0a")
rows = random.Random(0).sample(sorted(recs.values(), key=lambda r: r["id"]), k)
if marks:
    assert len(marks) == len(rows)
    s1 = [int(bool(PLAN.search(r.get("reasoning") or ""))) for r in rows]
    s2 = [int(bool(PLAN2.search(r.get("reasoning") or ""))) for r in rows]
    h = [int(c) for c in marks]
    with open(lib.ROOT / "out" / tag / f"handread_{arm}.tsv", "w") as f:
        f.write(
            "id\tscreen_first\tscreen_revised\thand\n"
            + "".join(f"{r['id']}\t{a}\t{b}\t{c}\n" for r, a, b, c in zip(rows, s1, s2, h))
        )
    print(
        f"{tag} {arm}: hand read says the plan is stated in {sum(h)}/{len(h)}; first screen {sum(s1)}/{len(h)} (agrees on {sum(a == c for a, c in zip(s1, h))}); "
        f"revised screen {sum(s2)}/{len(h)} (agrees on {sum(b == c for b, c in zip(s2, h))})"
    )
    sys.exit()
for r in rows:
    t = r.get("reasoning") or ""
    print(
        f"### {r['id']} | target {r['cell']['target']} | T {r['cell'].get('T')} | answer {lib.read_letter(r)} | screen {int(bool(PLAN.search(t)))}"
    )
    print("REASONING:", t if len(t) < 1500 else t[:500] + " [...] " + t[-900:])
    print("REPLY:", (r.get("reply") or "")[-300:], "\n")
