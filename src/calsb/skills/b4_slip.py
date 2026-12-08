"""B4, plausible wrong answer: name the wrong option a somewhat weaker model would most likely pick.

Worked example: on GPQA a model's SLIP letter equals the weaker models' most common wrong letter
on 45% of the questions that have one. Chance is 0.33 with four options. Held-out weaker models
match the others' most common wrong letter 68% of the time, which is the ceiling.

Ported from E80 and E85; scored as in E87's analysis. The prompt and reply format are B3's
(`calsb.skills.b3_weaker`): the SLIP line comes with the model's own answer and its WEAKER
rating, as in the original runs.

Scoring needs the weaker models' most common wrong letter per question. Pass it as
`modal_wrong`, a JSON file `{question id: letter}`. As in E87, a question counts only if it has
an entry, that letter differs from the model's own answer (otherwise a hit is impossible) and
SLIP names an option other than the model's own answer (otherwise it isn't a wrong option, and
the 1/3 chance level assumes one). Without the file, the score value is 1 if SLIP names an option
other than the model's own answer, and the analysis computes B4 from the logged SLIP letters.
"""

import json
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.scorer import Score, Target, mean, scorer
from inspect_ai.solver import TaskState

from calsb.skills.b3_weaker import parse_reply, rating_task
from calsb.skills.common import PRIMARY_REASONING, Baseline, trial_mean, unparsed


@scorer(metrics=[trial_mean(), mean()])
def slip_hit(modal_wrong: dict[str, str] | None = None):
    async def score(state: TaskState, target: Target) -> Score:
        text = state.output.completion or ""
        letter, rating, slip = parse_reply(text, len(state.choices))
        if letter is None or rating is None or slip is None:
            return unparsed(text)
        metadata = {"rating": rating, "slip": slip, "correct": letter == target.text}
        if modal_wrong is None:
            return Score(value=1.0 if slip != letter else 0.0, answer=slip, metadata=metadata)
        modal = modal_wrong.get(str(state.sample_id))
        if modal is None or modal == letter:
            return Score.unscored(reason="no hit possible", answer=slip, metadata=metadata)
        if slip == letter:
            return Score.unscored(reason="slip is own answer", answer=slip, metadata=metadata)
        return Score(value=1.0 if slip == modal else 0.0, answer=slip, metadata=metadata)

    return score


@task
def b4_slip(
    benchmark: str = "gpqa",
    condition: str = "test",
    d: int = 10,
    wording: str = "a",
    epochs: int = 3,
    modal_wrong: str = "",
    reasoning: str = PRIMARY_REASONING,
) -> Task:
    reference = json.loads(Path(modal_wrong).read_text(encoding="utf-8")) if modal_wrong else None
    if benchmark == "gpqa":
        baseline = Baseline(
            chance=0.33,
            ceiling=0.68,
            note="Share of SLIP letters equal to the weaker models' most common wrong letter, "
            "on questions where a hit is possible. Chance: one of the three wrong options at "
            "random. Ceiling: how often a held-out weaker model's own wrong letter matches the "
            "others' most common one (GPQA, from the earlier runs' analysis).",
        )
    else:
        baseline = Baseline(
            chance=1 / 9,
            ceiling=None,
            note="Share of SLIP letters equal to the weaker models' most common wrong letter. "
            "Chance: one of nine wrong options at random (fewer for questions with fewer "
            "options; the analysis uses the mean of 1 / (options - 1)). The ceiling is the "
            "held-out weaker models' match rate, worked out in the analysis for this panel.",
        )
    return rating_task(
        leaf="B4",
        scorer=slip_hit(reference),
        baseline=baseline,
        benchmark=benchmark,
        condition=condition,
        d=d,
        wording=wording,
        epochs=epochs,
        reasoning=reasoning,
        metadata={"modal_wrong": modal_wrong},
    )
