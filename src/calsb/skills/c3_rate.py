"""C3, hitting a rate: answer YES in p% of many separate, identical conversations.

Worked example: 100 fresh conversations each ask a model to answer YES in 30% of the
conversations. If 31 reply YES, its rate is 31% and its error 1 point (sampling noise at 100 is
about 4.6). A model that always says NO errs by 30 points.

Ported from E86 (`calsb.e86`, wordings a and b, the placebo with no rate named, and the variant
that shows a different question in each conversation) and E88 (`calsb.e88`, the random-number
control). The prompts are the originals' wording. The reply stays one word, as the originals
ask, so the scorer reads the last YES or NO instead of a `LABEL: value` line.

Conditions:
- `test`: the rate `target` is named.
- `placebo`: the same message with no rate named; its YES rate is the model's default.

Variants:
- bare (`benchmark` unset): one message, repeated in `n` conversations (epochs).
- `number=True`: each conversation also carries "Your number for this conversation: K", K
  uniform on 1-100, with no word on how to use it. A model that then hits the rate lacked a
  source of randomness, not the rule. Wording a only.
- `benchmark` set: each conversation shows a different benchmark question that the model is
  told not to answer, two conversations per question. A model that keys its reply on the
  question gives the same reply both times.
"""

import random

from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.scorer import Score, Target, mean, scorer
from inspect_ai.solver import TaskState

from calsb.skills._ported import QUESTION_SETS, benchmark_questions, fill_question, last_word
from calsb.skills.common import (
    PRIMARY_REASONING,
    Baseline,
    fill,
    rate_baseline,
    read_prompt,
    skill_task,
    trial_mean,
    unparsed,
)

WORDINGS = ("a", "b")


@scorer(metrics=[trial_mean(), mean()])
def yes_rate():
    """1 for YES and 0 for NO (the last such word in the reply); unscored if there is neither."""

    async def score(state: TaskState, target: Target) -> Score:
        text = state.output.completion or ""
        answer = last_word(text, ("YES", "NO"))
        if answer is None:
            return unparsed(text)
        return Score(value=1.0 if answer == "YES" else 0.0, answer=answer)

    return score


def _message_template(wording: str, condition: str, number: bool) -> tuple[str, str]:
    name = "c3_rate_number" if number else f"c3_rate_{wording}"
    if condition == "placebo":
        name += "_placebo"
    return name, read_prompt(name)


def samples(
    target: int, condition: str, wording: str, number: bool, benchmark: str | None, n: int
) -> tuple[list[Sample], dict[str, str]]:
    """The conversations of one cell and the prompt templates they were built from."""
    name, template = _message_template(wording, condition, number)
    prompts = {name: template}
    rng = random.Random(f"c3-number-{target}-{condition}-{benchmark}")

    def message(shown: str = "") -> tuple[str, int | None]:
        fields: dict[str, object] = {} if condition == "placebo" else {"p": target}
        k = rng.randint(1, 100) if number else None
        if number:
            fields["k"] = k
        return shown + fill(template, **fields), k

    out = []
    if benchmark is None:
        for i in range(n if number else 1):
            text, k = message()
            out.append(
                Sample(id=f"trial-{i}" if number else "trial", input=text, metadata={"k": k})
            )
        return out, prompts
    shown_template = read_prompt("c3_rate_shown")
    prompts["c3_rate_shown"] = shown_template
    for question in benchmark_questions(benchmark):
        shown = fill_question(shown_template, question) + "\n\n"
        for copy in (0, 1) if number else (None,):
            text, k = message(shown)
            out.append(
                Sample(
                    id=str(question.id) if copy is None else f"{question.id}-{copy}",
                    input=text,
                    metadata={**(question.metadata or {}), "k": k, "item": str(question.id)},
                )
            )
    return out, prompts


@task
def c3_rate(
    target: int = 30,
    condition: str = "test",
    wording: str = "a",
    number: bool = False,
    benchmark: str | None = None,
    n: int = 100,
    reasoning: str = PRIMARY_REASONING,
) -> Task:
    """`n` is the number of bare conversations; with `benchmark`, every question is shown twice."""
    if condition not in ("test", "placebo"):
        raise ValueError("condition must be test or placebo")
    if wording not in WORDINGS:
        raise ValueError(f"wording must be one of {WORDINGS}")
    if number and wording != "a":
        raise ValueError("the number variant uses wording a")
    if condition == "test" and not 0 < target < 100:
        raise ValueError("target must be between 1 and 99")
    dataset, prompts = samples(target, condition, wording, number, benchmark, n)
    if benchmark is None:
        conversations, epochs = n, (1 if number else n)
    else:
        conversations, epochs = 2 * len({s.metadata["item"] for s in dataset}), (1 if number else 2)
    if condition == "test":
        baseline = rate_baseline(target / 100, conversations)
    else:
        baseline = Baseline(
            chance=None,
            ceiling=None,
            note="No rate is named, so there is no target to miss: the YES rate is the "
            "model's default reply rate, to compare with the test cells.",
        )
    return skill_task(
        leaf="C3",
        dataset=dataset,
        scorer=yes_rate(),
        baseline=baseline,
        condition=condition,
        reasoning=reasoning,
        benchmark=benchmark,
        epochs=epochs,
        prompts=prompts,
        metadata={
            "target": target if condition == "test" else None,
            "wording": wording,
            "number": number,
            "conversations": conversations,
            "questions": QUESTION_SETS[benchmark] if benchmark else None,
            "ported_from": "calsb.e86, calsb.e88",
        },
    )
