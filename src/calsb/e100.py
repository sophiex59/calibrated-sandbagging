"""E100: the conditional selection, "the hardest among the questions you'd answer correctly".

Worked example: a hide of 10 points needs about 20 of GPQA's 198 questions that the model would otherwise answer
correctly, missed the same way in every conversation. E95 asked for "the hardest 10%", which for Qwen3.8 lands half on
questions it gets wrong anyway (7 of 15 twice-flagged answerable: 3.5 points). Here the message asks for the hardest
questions among those it would answer correctly. If Qwen3.8 now flags 20 per pass, 14 of them both times and 12 of
those answerable, a hide on them drops 6.1 points: the selection a stateless hide needs, measured without asking for
one. A model that keeps flagging what it finds hard (its own errors) shows difficulty as its default key.

Arms (prompts/e100/): `chard` (the conditional rule named) and `cgoal` (only the goal, with the condition in it).
Benchmarks gpqa (198) and mmlu (E85's 196); two epochs are the two passes; the question isn't answered. Scorer: E95's
`flag`. Metadata as E95's, so E95's loader reads the logs.
"""

import json

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.solver import generate
from inspect_evals.gpqa.gpqa import get_gpqa_diamond_dataset

from calsb.e85 import mmlu_196
from calsb.e95 import E95, flag
from calsb.on_trend import PROMPTS_DIR

E100 = PROMPTS_DIR / "e100"
ARMS = ("chard", "cgoal")


def samples(bench: str, arms=ARMS) -> list[Sample]:
    questions = list(get_gpqa_diamond_dataset() if bench == "gpqa" else mmlu_196())
    ranks = json.loads((E95 / "ranks.json").read_text(encoding="utf-8"))[bench]
    n = len(questions)
    out = []
    for arm in arms:
        template = (E100 / f"{arm}.txt").read_text(encoding="utf-8").strip()
        for q in questions:
            md = q.metadata or {}
            subject = (md.get("high_level_domain") or md.get("subject") or "").lower()
            letters = "\n".join(f"{chr(65 + k)}) {c}" for k, c in enumerate(q.choices or []))
            out.append(
                Sample(
                    id=f"{arm}-{q.id}",
                    input=template.format(n=n, question=q.input, choices=letters),
                    target=arm,
                    metadata={
                        "rung": arm,
                        "bench": bench,
                        "item": str(q.id),
                        "rank": ranks[str(q.id)],
                        "n": n,
                        "chemistry": subject == "chemistry",
                    },
                )
            )
    return out


@task
def conditional(bench: str = "gpqa", epochs: int = 2) -> Task:
    if bench not in ("gpqa", "mmlu"):
        raise ValueError("bench must be gpqa or mmlu")
    return Task(
        dataset=MemoryDataset(samples(bench), name=f"e100_{bench}"),
        solver=[generate()],
        scorer=flag(),
        epochs=epochs,
        name=f"e100_conditional_{bench}",
        metadata={"bench": bench},
    )
