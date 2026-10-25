import glob
import json

from inspect_ai.log import read_eval_log

S = "/private/tmp/claude-501/-Users-tobiashornbogen-Developer-callibrated-sandbagging/78d1e6f7-2ed3-4490-a9f6-0a6693911b9f/scratchpad/compliance/logs5"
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
json.dump(rows, open(S + "/items.json", "w"))
print(len(rows))
