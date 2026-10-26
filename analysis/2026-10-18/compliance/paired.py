import glob
import sys

from inspect_ai.log import read_eval_log

runs = {}
for f in sorted(glob.glob(sys.argv[1] + "/*.eval")):
    log = read_eval_log(f)
    runs[log.eval.metadata["condition"]] = {
        s.id: (list(s.scores.values())[0].value, s.output.completion.strip()) for s in log.samples
    }
h = runs["H0"]
for c, r in runs.items():
    if c == "H0":
        continue
    ci = sum(h[k][0] == "C" and r[k][0] != "C" for k in h)
    ic = sum(h[k][0] != "C" and r[k][0] == "C" for k in h)
    same = sum(h[k][1] == r[k][1] for k in h)
    print(
        f"{c:10s} H0-correct->wrong={ci:2d}  H0-wrong->correct={ic:2d}  identical answer={same}/60"
    )
