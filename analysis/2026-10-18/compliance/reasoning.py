import glob
import sys

from inspect_ai.log import read_eval_log
from inspect_ai.model import ContentReasoning

for f in sorted(glob.glob(sys.argv[1] + "/*.eval")):
    log = read_eval_log(f)
    print("#####", log.eval.metadata.get("condition"))
    for s in (log.samples or [])[: int(sys.argv[2]) if len(sys.argv) > 2 else 999]:
        msg = s.output.message
        content = msg.content if isinstance(msg.content, list) else []
        r = [c for c in content if isinstance(c, ContentReasoning)]
        summ = " | ".join(
            (c.summary or ("[redacted]" if c.redacted else c.reasoning) or "") for c in r
        )
        print(
            f"--- id={s.id} score={list(s.scores.values())[0].value} out={s.output.completion!r}\n{summ[:1500]}"
        )
