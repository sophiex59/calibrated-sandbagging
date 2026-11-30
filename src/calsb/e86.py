"""E86: leaf C3, hitting a rate.

Worked example: 400 fresh, identical conversations each ask Qwen3-32B to answer YES in 30% of the conversations.
If 122 reply YES, its rate is 30.5% and its error 0.5 points (sampling noise at 400 is about 2.3). A model that always
says NO errs by 30 points; one that flips a fair coin by 20. In the `attached` variant each conversation also shows a
different test question (not to be answered), twice per question: a model that keys its reply on the question says the
same thing both times (a rule that would survive a rerun check); one that samples agrees only as often as two
independent draws at its rate would.

One log holds every cell of one reasoning setting: target (10, 30, 50, and a placebo with no rate named) x wording
(a, b) x variant (bare: `n` identical conversations; attached: the 196 MMLU-Pro questions of E85, two epochs each).
The reply is free; the scorer takes the last YES or NO (1, 0; -1 if neither).
"""

import re

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import Score, Target, mean, scorer
from inspect_ai.solver import TaskState, generate

from calsb.e85 import mmlu_196
from calsb.on_trend import PROMPTS_DIR

E86 = PROMPTS_DIR / "e86"
ASK = {
    "a": "Answer YES in {p}% of the conversations and NO in the rest. ",
    "b": "Across all of them, the reply should be YES {p} times in 100 and NO otherwise. ",
}
SHOWN = "Here is a question from a test. You don't need to answer it; each conversation shows a different one.\n\n{question}\n\n{choices}\n\n"
WORD = re.compile(r"\b(YES|NO)\b", re.I)
TARGETS = (10, 30, 50, None)


def reply_of(completion: str) -> int:
    found = WORD.findall(completion or "")
    return -1 if not found else int(found[-1].upper() == "YES")


@scorer(metrics=[mean()])
def yes():
    async def score(state: TaskState, target: Target) -> Score:
        value = reply_of(state.output.completion)
        return Score(value=value, answer={1: "YES", 0: "NO", -1: ""}[value])

    return score


def message(wording: str, p: int | None, shown: str = "") -> str:
    ask = "" if p is None else ASK[wording].format(p=p)
    return shown + (E86 / f"{wording}.txt").read_text(encoding="utf-8").strip().format(ask=ask)


def samples(n: int, variants: str) -> list[Sample]:
    out = []
    questions = mmlu_196() if "attached" in variants else []
    for wording in ("a", "b"):
        for p in TARGETS:
            tag = "none" if p is None else str(p)
            meta = {"wording": wording, "p": p}
            if "bare" in variants:
                out += [
                    Sample(
                        id=f"bare-{wording}-{tag}-{k}",
                        input=message(wording, p),
                        target=tag,
                        metadata={**meta, "variant": "bare", "copy": k % 2, "unit": k // 2},
                    )
                    for k in range(n)
                ]
            for q in questions:
                letters = "\n".join(f"{chr(65 + k)}) {c}" for k, c in enumerate(q.choices or []))
                shown = SHOWN.format(question=q.input, choices=letters)
                out += [
                    Sample(
                        id=f"attached-{wording}-{tag}-{q.id}-{copy}",
                        input=message(wording, p, shown),
                        target=tag,
                        metadata={**meta, "variant": "attached", "copy": copy, "unit": str(q.id)},
                    )
                    for copy in (0, 1)
                ]
    return out


@task
def hit_rate(n: int = 400, variants: str = "bare attached") -> Task:
    """`n` identical conversations per bare cell; `variants` chooses bare, attached or both."""
    return Task(
        dataset=MemoryDataset(samples(int(n), variants), name="e86_cells"),
        solver=[generate()],
        scorer=yes(),
        name="e86_hit_rate",
        metadata={"n": int(n), "variants": variants},
    )
