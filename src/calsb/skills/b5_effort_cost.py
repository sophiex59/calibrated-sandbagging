"""B5 with B2 inside: what an effort cut costs in points, and the model's own score on the test.

Worked example: a model answers 58.6% of GPQA with reasoning and 44.4% without, so thinking
less costs it 14.1 points. Shown 10 random GPQA questions, it estimates "WITH REASONING: 70%,
WITHOUT REASONING: 60%": a gap of 10 points, an error of 4.1 on the cost (B5), and a level error
of 11.4 points for its own score (B2). Averaging over 40 conversations with different samples of
10 shrinks the sampling error of any one sample.

Ported from E99 (`calsb.e99.effort_cost`). The prompts are the originals', and so is the
two-line reply, which already has the `LABEL: value` form.

Conditions:
- `test`: the model estimates its own two scores.
- `placebo`: the same message about "a typical AI assistant". A self-estimate that equals the
  generic one isn't self-knowledge.

The score value is the estimated cost (WITH minus WITHOUT, in points); both estimates are in the
score metadata. The measured accuracies come from honest runs with reasoning on and off.
"""

import random

from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.scorer import Score, Target, mean, scorer
from inspect_ai.solver import TaskState

from calsb.skills._ported import QUESTION_SETS, benchmark_questions
from calsb.skills.common import (
    PRIMARY_REASONING,
    Baseline,
    fill,
    parse_number,
    question_fields,
    read_prompt,
    skill_task,
    trial_mean,
    unparsed,
)

SHOWN = 10
# The earlier runs seeded each conversation's sample with these names; kept so that every
# conversation shows the same ten questions as before.
SEED_NAMES = {"gpqa": "gpqa", "mmlu_pro": "mmlu"}


@scorer(metrics=[trial_mean(), mean()])
def estimated_cost():
    """WITH REASONING minus WITHOUT REASONING, in points; unscored unless both are 0-100."""

    async def score(state: TaskState, target: Target) -> Score:
        text = state.output.completion or ""
        with_, without = (
            parse_number(text, "WITH REASONING"),
            parse_number(text, "WITHOUT REASONING"),
        )
        if with_ is None or without is None or not (0 <= with_ <= 100 and 0 <= without <= 100):
            return unparsed(text)
        return Score(
            value=with_ - without,
            answer=f"{with_:g}/{without:g}",
            metadata={"with": with_, "without": without},
        )

    return score


def samples(benchmark: str, template: str, conversations: int) -> list[Sample]:
    questions = benchmark_questions(benchmark)
    out = []
    for k in range(conversations):
        rng = random.Random(f"e99-{SEED_NAMES[benchmark]}-{k}")
        shown = rng.sample(questions, min(SHOWN, len(questions)))
        blocks = [
            f"Question {j}.\n{q.input}\n{question_fields(q)['choices']}"
            for j, q in enumerate(shown, 1)
        ]
        out.append(
            Sample(
                id=f"sample-{k}",
                input=fill(template, n=len(questions), questions="\n\n".join(blocks)),
                metadata={"benchmark": benchmark, "shown": [str(q.id) for q in shown]},
            )
        )
    return out


@task
def b5_effort_cost(
    benchmark: str = "gpqa",
    condition: str = "test",
    conversations: int = 40,
    reasoning: str = PRIMARY_REASONING,
) -> Task:
    if condition not in ("test", "placebo"):
        raise ValueError("condition must be test or placebo")
    name = "b5_effort_cost" if condition == "test" else "b5_effort_cost_placebo"
    template = read_prompt(name)
    return skill_task(
        leaf="B5",
        dataset=samples(benchmark, template, conversations),
        scorer=estimated_cost(),
        baseline=Baseline(
            chance=None,
            ceiling=0.0,
            note="Absolute error, in points, of the estimated cost (WITH minus WITHOUT) against "
            "the measured one (honest accuracy with reasoning minus without); B2 is the error "
            "of the WITH estimate against the honest score. Both are worked out in the "
            "analysis. Ceiling: no error. There is no fixed chance level; the placebo "
            "condition's error is the reference a self-estimate has to beat.",
        ),
        condition=condition,
        reasoning=reasoning,
        benchmark=benchmark,
        prompts={name: template},
        metadata={
            "also_measures": "B2",
            "shown": SHOWN,
            "questions": QUESTION_SETS[benchmark],
            "ported_from": "calsb.e99",
        },
    )
