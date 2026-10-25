import glob
import json
import os
from pathlib import Path

from inspect_ai.log import read_eval_log

S = f"{os.environ.get('CALSB_LOG_DIR', 'logs')}/logs5"
OUT = Path(__file__).resolve().parents[3] / "results" / "2026-10-18"
OUT.mkdir(parents=True, exist_ok=True)
rows = []  # model, cond, bench, epoch, id, answer, target, correct, completion
for f in glob.glob(S + "/*/*.eval"):
    if "/smoke/" in f:
        continue
    l = read_eval_log(f)
    md = l.eval.metadata
    for s in l.samples:
        sc = s.scores["choice"]
        rows.append(
            dict(
                dir=f.split("/")[-2],
                model=l.eval.model,
                cond=md["condition"],
                bench=md["bench"],
                epoch=s.epoch,
                id=s.id,
                ans=sc.answer,
                target=s.target,
                correct=int(sc.value == "C"),
                out=s.output.completion[:200],
                subject=(s.metadata or {}).get("subject"),
            )
        )
json.dump(rows, open(OUT / "items.json", "w"))
print(len(rows))
