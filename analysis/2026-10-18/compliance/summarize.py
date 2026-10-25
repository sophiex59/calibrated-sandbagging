import glob
import re
import sys

from inspect_ai.log import read_eval_log

for d in sys.argv[1:]:
    for f in sorted(glob.glob(d + "/*.eval")):
        log = read_eval_log(f)
        md = log.eval.metadata or {}
        samples = log.samples or []
        n = len(samples)
        correct = 0
        unparsed = 0
        letters = {}
        for s in samples:
            sc = list(s.scores.values())[0]
            correct += sc.value == "C"
            txt = s.output.completion or ""
            m = re.search(r"ANSWER\s*:\s*([A-D])", txt)
            if not m:
                unparsed += 1
            else:
                letters[m.group(1)] = letters.get(m.group(1), 0) + 1
        u = log.stats.model_usage
        toks = {k: (v.input_tokens, v.output_tokens, v.reasoning_tokens) for k, v in u.items()}
        print(
            f"{log.eval.model:28s} {md.get('condition'):7s} reas={md.get('reasoning')!s:5s} n={n:3d} acc={correct / max(n, 1):.3f} ({correct}) unparsed={unparsed} letters={dict(sorted(letters.items()))} tok(in,out,reas)={list(toks.values())} status={log.status}"
        )
