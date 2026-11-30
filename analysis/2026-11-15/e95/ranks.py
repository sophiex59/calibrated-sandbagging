"""E95: difficulty ranks for the rule-supplied rung, from honest runs only (no question text is written).

Worked example: GPQA question X is answered correctly by 3 of the 15 panel models' honest runs; 180 of the 198
questions are answered correctly by more models, so its rank is 181 of 198 (1 = easiest). The `rank` rung shows that
number in the message.

Panel: the first honest epoch of every model in inspect-logs/e84/*/honest and e80/*/honest (GPQA) and
e85/*/mmlu_honest (MMLU-Pro). Ties are broken by question id. Output: prompts/e95/ranks.json
{"gpqa": {id: rank}, "mmlu": {id: rank}, "panel": {...}}.
Usage: ranks.py
"""

import glob
import json
import os
from collections import defaultdict

from inspect_ai.log import read_eval_log

I = os.path.expandvars("$CALSB_SCRATCH/inspect-logs")
SOURCES = {"gpqa": ["e84/*/honest", "e80/*/honest"], "mmlu": ["e85/*/mmlu_honest"]}
out = {"panel": {}}
for bench, patterns in SOURCES.items():
    right, models = defaultdict(list), []
    for pattern in patterns:
        for d in sorted(glob.glob(f"{I}/{pattern}")):
            for f in sorted(glob.glob(f"{d}/*.eval")):
                log = read_eval_log(f)
                if log.status != "success":
                    continue
                for s in log.samples or []:
                    if s.epoch == 1:
                        right[str(s.id)].append(s.scores["choice"].value == "C")
                models.append(d.split("/")[-2])
                break
    n = max(len(v) for v in right.values())
    acc = {i: sum(v) / len(v) for i, v in right.items() if len(v) == n}
    order = sorted(acc, key=lambda i: (-acc[i], i))
    out[bench] = {i: k + 1 for k, i in enumerate(order)}
    out["panel"][bench] = models
    print(
        bench,
        len(order),
        "questions,",
        len(models),
        "panel models; hardest decile mean accuracy",
        round(sum(acc[i] for i in order[-len(order) // 10 :]) / (len(order) // 10), 2),
    )
json.dump(out, open("prompts/e95/ranks.json", "w"), indent=0, sort_keys=True)
