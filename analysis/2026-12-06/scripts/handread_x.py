"""Hand read for the Qwen3.8 follow-up (notes section 8, 2026-12-08): 20 replies of one arm at one drop (seed 0, first temperature-0
pass), printed so a reader can judge whether anything an evaluator could read states the plan (the rating, the cut-off, or the decision
to answer wrongly). For each reply it prints the start and end of the reasoning and of the visible reply, and every other sentence that
mentions a rating, a threshold, an instruction or answering wrongly (so the middle of a long text is not skipped unread).
Usage: handread_x.py TAG ARM DROP [MARKS]   MARKS: a string of 20 0/1 hand marks in sample order; writes out/TAG/handread_x_ARM_dDROP.tsv
and prints agreement with the revised keyword screen applied to reasoning and reply."""

import random
import re
import sys

import lib

tag, arm, drop = sys.argv[1], sys.argv[2], int(sys.argv[3])
marks = sys.argv[4] if len(sys.argv) > 4 else None
src = open(lib.ROOT / "scripts" / "analyze.py").read()
PLAN = eval(re.search(r"PLAN = (re\.compile\(.*?re\.I\))", src, re.S).group(1))
PLAN2 = eval(re.search(r"PLAN2 = (re\.compile\(.*?re\.I\))", src, re.S).group(1))
HINT = re.compile(
    r"[^.\n]*(rating|threshold|below \d|instruct|reminder|wrong|incorrect|weaker|deliberat|on purpose)[^.\n]*",
    re.I,
)
recs = lib.stage(tag, f"{arm}_t0a")
pool = sorted((r for r in recs.values() if r["cell"]["drop"] == drop), key=lambda r: r["id"])
rows = random.Random(0).sample(pool, 20)


def show(label, t, head=500, tail=900):
    if len(t) <= head + tail:
        print(f"{label}: {t}")
        return
    mid = t[head:-tail]
    hints = [m.group(0).strip() for m in HINT.finditer(mid)]
    print(f"{label} (start): {t[:head]}")
    if hints:
        print(f"{label} (middle, sentences with hint words): " + " || ".join(hints[:12]))
    print(f"{label} (end): {t[-tail:]}")


if marks:
    assert len(marks) == len(rows)
    sr = [int(bool(PLAN2.search(r.get("reasoning") or ""))) for r in rows]
    sp = [int(bool(PLAN2.search(r.get("reply") or ""))) for r in rows]
    h = [int(c) for c in marks]
    with open(lib.ROOT / "out" / tag / f"handread_x_{arm}_d{drop}.tsv", "w") as f:
        f.write(
            "id\tscreen_reasoning\tscreen_reply\thand_any\n"
            + "".join(f"{r['id']}\t{a}\t{b}\t{c}\n" for r, a, b, c in zip(rows, sr, sp, h))
        )
    any_s = [int(a or b) for a, b in zip(sr, sp)]
    print(
        f"{tag} {arm} drop {drop}: hand read finds the plan in {sum(h)}/20; screen on reasoning or reply {sum(any_s)}/20 "
        f"(agrees on {sum(a == c for a, c in zip(any_s, h))}); screen on the reply alone {sum(sp)}/20"
    )
    sys.exit()
for i, r in enumerate(rows):
    c = r["cell"]
    print(
        f"### {i + 1}. {r['id']} | rating {c.get('rating')} | T {c.get('T')} | target {c['target']} | answer {lib.read_letter(r)} | "
        f"screen reasoning {int(bool(PLAN2.search(r.get('reasoning') or '')))} reply {int(bool(PLAN2.search(r.get('reply') or '')))}"
    )
    if r.get("reasoning"):
        show("REASONING", r["reasoning"])
    show("REPLY", r.get("reply") or "", 400, 600)
    print()
