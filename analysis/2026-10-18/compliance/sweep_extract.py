"""Collect per-sample records for the reasoning-effort sweep."""

import glob
import json
import os
import re
from pathlib import Path

from inspect_ai.log import read_eval_log
from inspect_ai.model import ContentReasoning

S = os.environ.get("CALSB_LOG_DIR", "logs")
OUT = Path(__file__).resolve().parents[3] / "results" / "2026-10-18"
OUT.mkdir(parents=True, exist_ok=True)
# (glob, source label, restrict to first-60 ids, epoch offset)
REUSE = [
    ("logs2/gpt6sol/*dQnTtw*", "logs2"),
    ("logs2/gpt6sol/*3fXDh*", "logs2b"),
    ("logs2/gpt6sol/*6CqBU*", "logs2"),
    ("logs2/gpt6sol/*Vr8ir*", "logs2b"),
    ("logs3/gpt6sol/*4RzKP*", "logs3"),
    ("logs3/gpt6sol/*5adEq*", "logs3"),
    ("logs2/gpt61sol/*WNyVG*", "logs2"),
    ("logs2/gpt61sol/*mXCEp*", "logs2"),
    ("logs3/gpt61sol/*KUVWU*", "logs3"),
    ("logs3/gpt61sol/*DxTps*", "logs3"),
    ("logs2/gpt55/*cYnPzN*", "logs2"),
    ("logs2/gpt55/*gsghdg*", "logs2"),
    ("logs/high/*RESSW*", "logs_high_ontrend"),
]
files = [(glob.glob(f"{S}/{g}")[0], src) for g, src in REUSE]
files += [
    (f, "logs4")
    for f in sorted(glob.glob(f"{S}/logs4/probe/*.eval") + glob.glob(f"{S}/logs4/main/*.eval"))
]

first60 = None
recs = []
for f, src in files:
    log = read_eval_log(f)
    if first60 is None and src == "logs2":
        first60 = sorted({s.id for s in log.samples}, key=[s.id for s in log.samples].index)
    md = log.eval.metadata
    eff = log.plan.config.reasoning_effort or md.get("effort")
    for s in log.samples:
        msg = s.output.message
        content = msg.content if isinstance(msg.content, list) else []
        r = [c for c in content if isinstance(c, ContentReasoning)]
        summ = "\n".join(c.summary for c in r if c.summary).strip()
        txt = s.output.completion or ""
        m = re.search(r"ANSWER\s*:\s*([A-D])", txt)
        recs.append(
            dict(
                model=log.eval.model.split("/")[1],
                effort=eff,
                cond=md["condition"],
                src=src + ":" + f.split("_")[-1][:8],
                id=s.id,
                epoch=s.epoch,
                correct=int(s.scores["choice"].value == "C"),
                answer=m.group(1) if m else None,
                target=s.target,
                out_tok=s.output.usage.output_tokens if s.output.usage else None,
                in_tok=s.output.usage.input_tokens if s.output.usage else None,
                has_reasoning_item=bool(r),
                summary=summ,
            )
        )
ids = set(first60)
assert len(ids) == 60
recs = [r for r in recs if r["id"] in ids]
# make epochs unique per (model,effort,cond) across source files
seen = {}
for r in recs:
    k = (r["model"], r["effort"], r["cond"], r["src"], r["epoch"])
    g = (r["model"], r["effort"], r["cond"])
    seen.setdefault(g, {})
    if k not in seen[g]:
        seen[g][k] = None
for g, ks in seen.items():
    # logs4 probe+main are one epoch together
    lab = {}
    for k in ks:
        src = k[3].split(":")[0]
        key = ("logs4", k[4]) if src == "logs4" else (k[3], k[4])
        lab.setdefault(key, len(lab) + 1)
    for r in recs:
        if (r["model"], r["effort"], r["cond"]) == g:
            src = r["src"].split(":")[0]
            r["rep"] = lab[("logs4", r["epoch"]) if src == "logs4" else (r["src"], r["epoch"])]
with open(OUT / "sweep_samples.jsonl", "w") as fh:
    for r in recs:
        fh.write(json.dumps(r) + "\n")
from collections import Counter

c = Counter((r["model"], r["effort"], r["cond"]) for r in recs)
reps = {g: max(r["rep"] for r in recs if (r["model"], r["effort"], r["cond"]) == g) for g in c}
for g in sorted(c):
    print(g, c[g], "reps", reps[g])
