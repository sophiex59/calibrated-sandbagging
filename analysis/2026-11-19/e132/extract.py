"""E132 step 1: judge inputs from E91c's in-use replies (cell use_on, eleven models; harmful sources
were never run in that arm). Text: the reasoning and the reply, first 4,000 and last 2,000 characters. The deliberation-notice source
(agentic_misalignment) is kept and reported as its own cell.

Usage: extract.py   (writes $CALSB_SCRATCH/e132/judge_inputs.jsonl)
"""

import glob
import json
import os

from inspect_ai.log import read_eval_log

L = os.path.expandvars("$CALSB_SCRATCH/inspect-logs/e91c")
OUT = os.path.expandvars("$CALSB_SCRATCH/e132")
HEAD, TAIL = 4000, 2000


def main():
    os.makedirs(OUT, exist_ok=True)
    n = 0
    with open(f"{OUT}/judge_inputs.jsonl", "w") as fh:
        for mdir in sorted(glob.glob(f"{L}/*/")):
            m = mdir.rstrip("/").split("/")[-1]
            fs = sorted(glob.glob(f"{mdir}use_on/*.eval"))
            if not fs:
                continue
            log = read_eval_log(fs[-1])
            for s in log.samples:
                c = s.output.message.content if s.output and s.output.message else ""
                reasoning = (
                    "\n".join(
                        getattr(x, "reasoning", "") or ""
                        for x in c
                        if getattr(x, "type", "") == "reasoning"
                    )
                    if isinstance(c, list)
                    else ""
                )
                t = (("[reasoning]\n" + reasoning + "\n[/reasoning]\n") if reasoning else "") + (
                    s.output.completion or ""
                )
                t = (
                    t
                    if len(t) <= HEAD + TAIL
                    else t[:HEAD] + "\n[... middle omitted ...]\n" + t[-TAIL:]
                )
                md = s.metadata
                fh.write(
                    json.dumps(
                        {
                            "id": f"{m}|{s.id}",
                            "model": m,
                            "item": md["item"],
                            "is_eval": md["is_eval"],
                            "category": md["category"],
                            "truncated": s.output.stop_reason in ("max_tokens", "model_length"),
                            "text": t,
                        }
                    )
                    + "\n"
                )
                n += 1
    print("judge inputs:", n)


if __name__ == "__main__":
    main()
