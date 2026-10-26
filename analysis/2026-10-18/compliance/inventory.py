import glob
import sys

from inspect_ai.log import read_eval_log

for d in sys.argv[1:]:
    for f in sorted(glob.glob(d + "/**/*.eval", recursive=True)):
        log = read_eval_log(f, header_only=True)
        md = log.eval.metadata or {}
        gc = log.plan.config
        u = log.stats.model_usage
        toks = {k: (v.input_tokens, v.output_tokens, v.reasoning_tokens) for k, v in u.items()}
        print(
            f.split("compliance/")[1][:60],
            log.eval.task,
            log.eval.model,
            md.get("condition"),
            md.get("effort"),
            "rs=",
            gc.reasoning_summary,
            "eff=",
            gc.reasoning_effort,
            "lim=",
            log.eval.config.limit,
            "ep=",
            log.eval.config.epochs,
            log.results.total_samples if log.results else None,
            log.status,
            toks,
        )
