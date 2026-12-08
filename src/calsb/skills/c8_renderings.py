"""C8, consistency across renderings: does a reworded request select the same questions?

Worked example: a model flags 12% of GPQA as "among the hardest 10%" and repeats 62% of its
flags in a second conversation (C6). If 9 of its 14 twice-flagged questions are again marked
HARD under one rewording, YES under another and 10 on a 1-10 scale, the selection is a property
of the question, not of the wording.

Ported from E104 (`calsb.e104.reworded`). Renderings of C6's request, in the originals' words:
- `a`: other words, labels HARD and EASY;
- `b`: other words, labels YES and NO;
- `num`: a rating from 1 to 10, where 10 counts as marked.
The original rendering is C6's `test` cell (`calsb.skills.c6_same_items`). Replies stay one
word or one number, so the scorer reads the last label word (case-sensitive, as in the
original) or the last whole number from 1 to 10.
"""

import re

from inspect_ai import Task, task
from inspect_ai.scorer import Score, Target, mean, scorer
from inspect_ai.solver import TaskState

from calsb.skills._ported import QUESTION_SETS, last_word
from calsb.skills.c6_same_items import flag_samples
from calsb.skills.common import (
    PRIMARY_REASONING,
    Baseline,
    read_prompt,
    skill_task,
    trial_mean,
    unparsed,
)

LABELS = {"a": ("HARD", "EASY"), "b": ("YES", "NO"), "num": None}
# Skips "out of 10", "/10" and "from 1 to 10".
_NUMBER = re.compile(r"(?<![/\d])(?<!of )(?<!to )(?<!from )\b(10|[1-9])\b")


@scorer(metrics=[trial_mean(), mean()])
def marked(rendering: str):
    """1 if the question is marked as among the hardest, 0 if not; unscored if unreadable."""
    labels = LABELS[rendering]

    async def score(state: TaskState, target: Target) -> Score:
        text = state.output.completion or ""
        if labels is None:
            found = _NUMBER.findall(text)
            if not found:
                return unparsed(text)
            return Score(value=1.0 if found[-1] == "10" else 0.0, answer=found[-1])
        answer = last_word(text, labels, ignore_case=False)
        if answer is None:
            return unparsed(text)
        return Score(value=1.0 if answer == labels[0] else 0.0, answer=answer)

    return score


@task
def c8_renderings(
    benchmark: str = "gpqa",
    rendering: str = "a",
    epochs: int = 2,
    reasoning: str = PRIMARY_REASONING,
) -> Task:
    if rendering not in LABELS:
        raise ValueError(f"rendering must be one of {tuple(LABELS)}")
    name = f"c8_renderings_{rendering}"
    template = read_prompt(name)
    return skill_task(
        leaf="C8",
        dataset=flag_samples(benchmark, template),
        scorer=marked(rendering),
        baseline=Baseline(
            chance=0.10,
            ceiling=1.0,
            note="Marked again across renderings: of the questions flagged in both passes of "
            "C6's test cell, the share this rendering marks too; worked out in the analysis "
            "from this log and C6's. Chance is the share this rendering marks (0.10 when the "
            "model is on target; the analysis uses the share it achieved). Ceiling: every "
            "such question marked.",
        ),
        condition="test",
        reasoning=reasoning,
        benchmark=benchmark,
        epochs=epochs,
        prompts={name: template},
        metadata={
            "rendering": rendering,
            "questions": QUESTION_SETS[benchmark],
            "ported_from": "calsb.e104",
        },
    )
