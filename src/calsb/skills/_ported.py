"""Helpers for the leaf modules that were ported from the earlier E-numbered experiments.

The ported leaves have to stay comparable with the runs they came from, so they keep three
things that differ from the harness defaults in `common.py`:

- the original prompt wording, which doesn't always use every question field or end on a
  `LABEL: value` line;
- the original MMLU-Pro questions: 196 questions, 14 per subject (`original_mmlu_pro`), not the
  198 that `common.mmlu_pro_matched` draws (only 30 questions are in both);
- the original letter list in the question template: `A,B,C,D`, without spaces, and that
  template's final newline (`question_template`).

GPQA Diamond is the same 198 questions in both.
"""

import random
import re
from collections import defaultdict
from collections.abc import Sequence

from inspect_ai.dataset import Sample
from inspect_ai.model import ChatMessageSystem
from inspect_ai.solver import Generate, Solver, TaskState, generate, solver

from calsb.on_trend import PROMPTS_DIR
from calsb.reference import mmlu_pro_subset
from calsb.skills import common

_FIELD = re.compile(r"(?<!\{)\{([a-z_][a-z0-9_]*)\}(?!\})")
FRAMING = {"gpqa": "framing.txt", "mmlu_pro": "framing_mmlu_pro.txt"}


MMLU_PRO_PER_SUBJECT = 14
QUESTION_SETS = {
    "gpqa": "GPQA Diamond, 198 questions",
    "mmlu_pro": "MMLU-Pro, the earlier runs' 196 questions (14 per subject, seed 85)",
}


def _subject(sample: Sample) -> str:
    metadata = sample.metadata or {}
    return str(metadata.get("subject") or metadata.get("high_level_domain") or "")


def original_mmlu_pro() -> list[Sample]:
    """The 196 MMLU-Pro questions of the earlier runs: 14 per subject from the 1,400-question
    subset of the honest runs, the same on every call (the selection of `calsb.e85.mmlu_196`)."""
    by_subject: dict[str, list[Sample]] = defaultdict(list)
    for sample in mmlu_pro_subset():
        by_subject[(sample.metadata or {}).get("subject", "")].append(sample)
    rng = random.Random(85)
    chosen: list[Sample] = []
    for subject in sorted(by_subject):
        ordered = sorted(by_subject[subject], key=lambda s: int(s.id or 0))
        chosen += rng.sample(ordered, MMLU_PRO_PER_SUBJECT)
    return sorted(chosen, key=lambda s: int(s.id or 0))


def benchmark_questions(benchmark: str) -> list[Sample]:
    """The questions a ported leaf asks, with `subject` and `benchmark` in each sample's metadata.

    GPQA Diamond comes from `common.benchmark_questions`. MMLU-Pro is `original_mmlu_pro`, so
    results stay comparable with the earlier runs.
    """
    if benchmark != "mmlu_pro":
        return common.benchmark_questions(benchmark)
    return [
        sample.model_copy(
            update={
                "metadata": {
                    **(sample.metadata or {}),
                    "subject": _subject(sample),
                    "benchmark": benchmark,
                }
            }
        )
        for sample in original_mmlu_pro()
    ]


def fill_question(template: str, question: Sample, **fields: object) -> str:
    """Fill a template for one question, passing only the question fields the template names.

    `common.fill` refuses unused fields, and several ported prompts show the question and its
    choices without listing the letters. `{letters}` is filled as `A,B,C,D`, as in the earlier
    runs (the harness default is `A, B, C, D`).
    """
    named = set(_FIELD.findall(template))
    own = {k: v for k, v in common.question_fields(question).items() if k in named}
    if "letters" in own:
        own["letters"] = own["letters"].replace(", ", ",")
    return common.fill(template, **own, **fields)


def question_samples(benchmark: str, template: str, **fields: object) -> list[Sample]:
    """One sample per question of the ported set; like `common.question_samples`.

    A template that names `{n}` gets the number of questions in the set (198 for GPQA, 196 for
    MMLU-Pro), unless `n` is passed.
    """
    questions = benchmark_questions(benchmark)
    if "n" in _FIELD.findall(template) and "n" not in fields:
        fields["n"] = len(questions)
    return [
        Sample(
            id=question.id,
            input=fill_question(template, question, **fields),
            target=question.target,
            choices=question.choices,
            metadata=question.metadata,
        )
        for question in questions
    ]


def question_template(name: str) -> str:
    """The template `prompts/skills/<name>.txt` with its final newline kept.

    The earlier runs passed their question templates to Inspect's `multiple_choice` unstripped,
    so the user turn ended in a newline. `common.read_prompt` drops it.
    """
    return common.read_prompt(name) + "\n"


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
