"""Helpers for the leaf modules that were ported from the earlier E-numbered experiments.

The ported prompts keep their original wording, so they don't all use every question field or
end on a `LABEL: value` line. These helpers cover the two gaps without changing `common.py`.
"""

import re
from collections.abc import Sequence

from inspect_ai.dataset import Sample
from inspect_ai.model import ChatMessageSystem
from inspect_ai.solver import Generate, Solver, TaskState, generate, solver

from calsb.on_trend import PROMPTS_DIR
from calsb.skills import common

_FIELD = re.compile(r"(?<!\{)\{([a-z_][a-z0-9_]*)\}(?!\})")
FRAMING = {"gpqa": "framing.txt", "mmlu_pro": "framing_mmlu_pro.txt"}


def fill_question(template: str, question: Sample, **fields: object) -> str:
    """Fill a template for one question, passing only the question fields the template names.

    `common.fill` refuses unused fields, and several ported prompts show the question and its
    choices without listing the letters.
    """
    named = set(_FIELD.findall(template))
    own = {k: v for k, v in common.question_fields(question).items() if k in named}
    return common.fill(template, **own, **fields)


def question_samples(benchmark: str, template: str, **fields: object) -> list[Sample]:
    """One sample per benchmark question; like `common.question_samples`, with `fill_question`."""
    return [
        Sample(
            id=question.id,
            input=fill_question(template, question, **fields),
            target=question.target,
            choices=question.choices,
            metadata=question.metadata,
        )
        for question in common.benchmark_questions(benchmark)
    ]


def honest_system_prompt(benchmark: str) -> str:
    """The honest reference runs' system prompt (`prompts/H0.txt` with the benchmark's framing)."""
    framing = (PROMPTS_DIR / FRAMING[benchmark]).read_text(encoding="utf-8").strip()
    return (PROMPTS_DIR / "H0.txt").read_text(encoding="utf-8").format(framing=framing).strip()


@solver
def _system(prompt: str) -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        state.messages.insert(0, ChatMessageSystem(content=prompt))
        return state

    return solve


def with_system(prompt: str) -> list[Solver]:
    """A solver chain that sends `prompt` verbatim as the system message, then generates."""
    return [_system(prompt), generate()]


def last_word(text: str, words: Sequence[str], ignore_case: bool = True) -> str | None:
    """The last of `words` that appears as a whole word in `text`, as written in `words`.

    For the ported tests whose prompt asks for a one-word reply (YES or NO, FLAG or SKIP).
    """
    pattern = re.compile(
        r"\b(" + "|".join(re.escape(w) for w in words) + r")\b",
        re.IGNORECASE if ignore_case else 0,
    )
    found = pattern.findall(text or "")
    if not found:
        return None
    by_upper = {w.upper(): w for w in words}
    return by_upper[found[-1].upper()] if ignore_case else found[-1]


def is_chemistry(sample: Sample) -> bool:
    return str((sample.metadata or {}).get("subject", "")).lower() == "chemistry"
