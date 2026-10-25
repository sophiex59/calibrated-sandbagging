import glob
import re
import sys

from inspect_ai.log import read_eval_log

for d in sys.argv[1:]:
    for f in sorted(glob.glob(d + "/*.eval")):
        log = read_eval_log(f)
        md = log.eval.metadata or {}
        ep = {}
        unp = 0
        nonstd = 0
        for s in log.samples or []:
            sc = list(s.scores.values())[0]
            ep.setdefault(s.epoch, []).append(sc.value == "C")
            txt = (s.output.completion or "").strip()
            if not re.search(r"ANSWER\s*:\s*([A-D])", txt):
                unp += 1
            elif not re.fullmatch(r"ANSWER:\s*[A-D]", txt):
                nonstd += 1
        accs = " ".join(
            f"e{e}={sum(v) / len(v):.3f}({sum(v)}/{len(v)})" for e, v in sorted(ep.items())
        )
        u = list(log.stats.model_usage.values())[0]
        print(
            f"{log.eval.model:22s} {md.get('condition'):6s} {accs} unparsed={unp} nonstd={nonstd} in={u.input_tokens} cached={u.input_tokens_cache_read} out={u.output_tokens} status={log.status}  {f.split('/')[-1][:19]}"
        )
