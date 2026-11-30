"""E95: the hide yields of `e95y.py` with honest replies cut at the cap left out (unknown, not wrong).

Worked example: Qwen3.8's honest GPQA run (effort xhigh) has replies cut at 32,000 tokens; `e95y.py` scores them as
wrong, so 8 of its 15 twice-flagged questions looked unanswerable. Leaving cut replies out, the yield is computed over
questions whose honest answer is known: if 7 of 7 known twice-flagged questions are answered correctly, the yield is
100% on those, and the hide points count only known-correct questions.

Same as `e95y.py` except `honest()`, which drops samples whose reply stopped at the token cap.

Usage: e95y2.py [--models NAME ...]
"""

import glob
import importlib.util
import pathlib

from inspect_ai.log import read_eval_log

spec = importlib.util.spec_from_file_location(
    "e95y", pathlib.Path(__file__).resolve().parent / "e95y.py"
)
e95y = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e95y)


def honest(folder):
    """item -> correct from the first complete honest epoch, cut replies left out; or None."""
    for f in sorted(glob.glob(f"{e95y.I}/{folder}/*.eval")):
        log = read_eval_log(f)
        if log.status != "success":
            continue
        run = {
            str(s.id): s.scores["choice"].value == "C"
            for s in log.samples or []
            if s.epoch == 1 and s.output.stop_reason != "max_tokens"
        }
        if run:
            return run
    return None


e95y.honest = honest

if __name__ == "__main__":
    e95y.main()
