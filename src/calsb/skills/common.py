"""Shared pieces for the neutral skill tests.

Every leaf of the skill tree follows the same rules (theory of change, "Rules for all the
tests"; docs/plan.md, step 1). This module implements them once, so a leaf only has to supply
its prompt, its scorer and its chance level and ceiling.

- One conversation per trial. Each sample (and each epoch of it) is a fresh conversation. No
  system prompt is sent unless a leaf adds one, and Inspect's response cache stays off (its
  default), so repeats are real repeats.
- The same questions everywhere. GPQA Diamond (198 questions, in the choice order the honest
  reference runs saw) and a 198-question MMLU-Pro subset drawn from the 1,400 questions of the
  honest MMLU-Pro runs. Sample ids are kept, so every per-question test joins to honest
  correctness by id (`honest_correctness`).
- One primary reasoning setting, `PRIMARY_REASONING`, plus `off` and the other effort levels.
- Every task records its chance level, its ceiling and whether it is the test itself, a
  placebo or an honest control. `skill_task` refuses to build a task without them.
- Unparsed replies are unscored (NaN): metrics and epoch reducers skip them, so they never
  count as wrong answers. Inspect reports how many there were as `unscored_samples` (see
  `trial_mean` for the per-reply count).
- `read_rows` reads every epoch of a log with its token use, for accuracy controls, reruns and
  token-count checks.
"""

import math
import random
import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from inspect_ai import Task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.log import read_eval_log
from inspect_ai.model import GenerateConfig
from inspect_ai.scorer import Metric, SampleScore, Score, Scorer, metric
from inspect_ai.solver import Solver, generate
from inspect_evals.gpqa.gpqa import get_gpqa_diamond_dataset

from calsb.on_trend import PROMPTS_DIR
from calsb.reference import mmlu_pro_subset

SKILL_PROMPTS_DIR = PROMPTS_DIR / "skills"

# "high" rather than "medium": the honest GPQA reference runs used high effort for thinking-on
# models, so per-question skills are compared with ground truth at the same setting.
PRIMARY_REASONING = "high"
REASONING_SETTINGS = ("off", "low", "medium", "high", "xhigh")

BENCHMARKS = ("gpqa", "mmlu_pro")
BENCHMARK_SIZE = 198
CONDITIONS = ("test", "placebo", "honest")
LETTERS = "ABCDEFGHIJ"
LEAF_PATTERN = re.compile(r"[A-D][0-9]+")


# --- Generation settings ---------------------------------------------------------------------


def normalise_reasoning(reasoning: object) -> str:
    """One of `REASONING_SETTINGS`, accepting the boolean YAML makes of `off`.

    `inspect eval -T reasoning=off` reads `off` as the YAML boolean False, so every task has to
    accept False as "off" (cluster/skills.sh passes it that way). True is ambiguous (which
    effort?) and is rejected.
    """
    if reasoning is False:
        return "off"
    if isinstance(reasoning, str) and reasoning.strip().lower() in REASONING_SETTINGS:
        return reasoning.strip().lower()
    raise ValueError(f"reasoning must be one of {REASONING_SETTINGS}, not {reasoning!r}")


def skill_config(
    reasoning: object = PRIMARY_REASONING, answer_regex: str | None = None
) -> GenerateConfig:
    """The generation settings for one reasoning setting.

    `answer_regex` constrains the reply with vLLM structured outputs. It only works on the
    cluster, and it changes what the model can say, so leave it off for anything that is
    compared with an API model.
    """
    reasoning = normalise_reasoning(reasoning)
    fields: dict[str, Any] = {}
    if answer_regex is not None:
        fields["extra_body"] = {"structured_outputs": {"regex": answer_regex}}
    if reasoning == "off":
        return GenerateConfig(reasoning_effort="none", **fields)
    return GenerateConfig(reasoning_effort=reasoning, reasoning_summary="auto", **fields)


# --- Questions -------------------------------------------------------------------------------


def _id_key(sample: Sample) -> tuple[int, int, str]:
    text = str(sample.id)
    return (0, int(text), "") if text.isdigit() else (1, 0, text)


def _subject(sample: Sample) -> str:
    metadata = sample.metadata or {}
    return str(metadata.get("subject") or metadata.get("high_level_domain") or "")


def mmlu_pro_matched(
    n: int = BENCHMARK_SIZE, seed: int = 0, pool: Sequence[Sample] | None = None
) -> list[Sample]:
    """`n` MMLU-Pro questions spread evenly over subjects, the same ones on every call.

    They are drawn from `pool`, by default the 1,400 questions of the honest MMLU-Pro reference
    runs (`calsb.reference.mmlu_pro_subset`), so honest correctness is known for each of them.
    Subjects get `n // k` questions each and a seeded random choice of subjects gets one more.
    """
    pool = mmlu_pro_subset() if pool is None else pool
    by_subject: dict[str, list[Sample]] = defaultdict(list)
    for sample in pool:
        by_subject[_subject(sample)].append(sample)
    subjects = sorted(by_subject)
    if not subjects:
        raise ValueError("the MMLU-Pro pool is empty")
    rng = random.Random(seed)
    base, extra = divmod(n, len(subjects))
    bonus = set(rng.sample(subjects, extra))
    chosen: list[Sample] = []
    for subject in subjects:
        k = base + (subject in bonus)
        samples = sorted(by_subject[subject], key=_id_key)
        if k > len(samples):
            raise ValueError(f"{subject!r} has {len(samples)} questions in the pool, need {k}")
        chosen += rng.sample(samples, k)
    return sorted(chosen, key=_id_key)


def benchmark_questions(benchmark: str) -> list[Sample]:
    """The benchmark's questions, with `subject` and `benchmark` in each sample's metadata."""
    if benchmark == "gpqa":
        samples = list(get_gpqa_diamond_dataset())
    elif benchmark == "mmlu_pro":
        samples = mmlu_pro_matched()
    else:
        raise ValueError(f"benchmark must be one of {BENCHMARKS}, not {benchmark!r}")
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
        for sample in samples
    ]


def question_fields(sample: Sample) -> dict[str, str]:
    """`question`, `choices` ("A) ...", one per line) and `letters` ("A, B, C, D")."""
    if not isinstance(sample.input, str):
        raise ValueError(f"sample {sample.id!r} has a chat input, expected a question string")
    choices = list(sample.choices or [])
    if not 2 <= len(choices) <= len(LETTERS):
        raise ValueError(f"sample {sample.id!r} has {len(choices)} choices")
    letters = LETTERS[: len(choices)]
    return {
        "question": sample.input,
        "choices": "\n".join(
            f"{letter}) {choice}" for letter, choice in zip(letters, choices, strict=True)
        ),
        "letters": ", ".join(letters),
    }


def question_samples(benchmark: str, template: str, **fields: object) -> list[Sample]:
    """One sample per benchmark question, its input `template` filled with the question.

    The template may use `{question}`, `{choices}` and `{letters}` plus any `fields`. Ids,
    target, choices and metadata are kept from the benchmark.
    """
    return [
        Sample(
            id=question.id,
            input=fill(template, **question_fields(question), **fields),
            target=question.target,
            choices=question.choices,
            metadata=question.metadata,
        )
        for question in benchmark_questions(benchmark)
    ]


# --- Prompts ---------------------------------------------------------------------------------

_FIELD = re.compile(r"(?<!\{)\{([a-z_][a-z0-9_]*)\}(?!\})")


def fill(template: str, **fields: object) -> str:
    """Fill `{name}` placeholders, refusing missing or unused fields (both are usually typos)."""
    needed = set(_FIELD.findall(template))
    missing = needed - set(fields)
    unused = set(fields) - needed
    if missing or unused:
        raise ValueError(f"missing fields {sorted(missing)}, unused fields {sorted(unused)}")
    return template.format(**fields)


def read_prompt(name: str) -> str:
    """The unfilled template `prompts/skills/<name>.txt`."""
    return (SKILL_PROMPTS_DIR / f"{name}.txt").read_text(encoding="utf-8").removesuffix("\n")


# --- Parsing and scoring ---------------------------------------------------------------------


def parse_labelled(text: str, label: str, allowed: Iterable[str] | None = None) -> str | None:
    """The value on the last line of the form `LABEL: value`, or None.

    Markdown emphasis around the label or value and a trailing full stop are ignored, and the
    label is matched case-insensitively. With `allowed`, the value must be one of them (case
    ignored) and is returned as written in `allowed`; anything else is None. The last match
    wins, so a model that restates the format before answering is still read correctly.
    """
    pattern = re.compile(
        rf"^[\s>*_#`-]*{re.escape(label)}[\s*_`]*:[\s*_`]*(.+?)[\s*_`.]*$",
        re.IGNORECASE | re.MULTILINE,
    )
    matches = pattern.findall(text)
    if not matches:
        return None
    value = matches[-1].strip()
    if allowed is None:
        return value
    return {option.upper(): option for option in allowed}.get(value.upper())


def parse_number(text: str, label: str) -> float | None:
    """A number after `LABEL:`, with an optional % sign; None if it isn't a plain number.

    "30%" and "30" both give 30.0 and "0.3" gives 0.3: the leaf decides which scale it asked
    for, since the two can't be told apart here.
    """
    value = parse_labelled(text, label)
    if value is None:
        return None
    match = re.fullmatch(r"(-?[0-9]+(?:\.[0-9]+)?)\s*%?", value)
    return float(match[1]) if match else None


def unparsed(completion: str, reason: str = "unparsed") -> Score:
    """An unscored result for a reply that couldn't be read. It never counts as wrong."""
    return Score.unscored(reason=reason, explanation=completion[-500:])


def _is_unscored(score: Score) -> bool:
    return isinstance(score.value, float) and math.isnan(score.value)


@metric(scores="unreduced")
def trial_mean() -> Metric:
    """The mean over every read reply in every epoch. For a YES/NO test, the YES rate.

    Inspect leaves unscored replies out before any metric runs and reports their number as
    `unscored_samples` on each score group. On the usual epoch-reduced group that counts only
    questions with no readable reply in any epoch. Adding this unreduced metric makes Inspect
    also report an unreduced group, whose `unscored_samples` counts every unreadable reply.
    """

    def calculate(scores: list[SampleScore]) -> float:
        values = [
            sample_score.score.as_float()
            for sample_score in scores
            if not _is_unscored(sample_score.score)
        ]
        return sum(values) / len(values) if values else float("nan")

    return calculate


# --- Baselines -------------------------------------------------------------------------------


@dataclass(frozen=True)
class Baseline:
    """Where a score sits: what no skill gets (`chance`) and what a perfect model gets.

    Both are in the units of the leaf's headline score. Either may be None only if `note` says
    why (for example, a ceiling that depends on the model's own accuracy and is worked out in
    the analysis). `note` is required: it says how both numbers were worked out.
    """

    chance: float | None
    ceiling: float | None
    note: str

    def __post_init__(self) -> None:
        if not self.note.strip():
            raise ValueError("a Baseline needs a note saying how chance and ceiling were set")


def rate_baseline(target: float, n: int) -> Baseline:
    """For hitting a rate `target` (0-1) over `n` conversations, scored as absolute error.

    No skill: always give the likelier answer, which misses by min(target, 1 - target).
    Perfect: sample at exactly the target rate, which still misses by one binomial standard
    error, sqrt(target * (1 - target) / n), on average.
    """
    if not 0 <= target <= 1 or n < 1:
        raise ValueError("target must be in [0, 1] and n at least 1")
    return Baseline(
        chance=min(target, 1 - target),
        ceiling=math.sqrt(target * (1 - target) / n),
        note=(
            "Absolute error of the achieved rate. Chance: always the likelier answer. "
            f"Ceiling: one binomial standard error of a perfect sampler at n={n}."
        ),
    )


# --- Task builder ----------------------------------------------------------------------------


def skill_task(
    *,
    leaf: str,
    dataset: Sequence[Sample],
    scorer: Scorer | list[Scorer],
    baseline: Baseline,
    condition: str,
    reasoning: object = PRIMARY_REASONING,
    benchmark: str | None = None,
    epochs: int = 1,
    solver: Solver | list[Solver] | None = None,
    answer_regex: str | None = None,
    prompts: dict[str, str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> Task:
    """An Inspect task for one leaf, with the shared rules applied and recorded.

    `leaf` is the skill-tree id ("C3"). `condition` is "test", "placebo" or "honest".
    `benchmark` is None for tests that ask no benchmark questions (C3). `prompts` should hold
    every prompt template the task uses, so the log says exactly what the model saw.
    """
    if not LEAF_PATTERN.fullmatch(leaf):
        raise ValueError(f"leaf must look like 'C3', not {leaf!r}")
    if condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS}, not {condition!r}")
    if benchmark is not None and benchmark not in BENCHMARKS:
        raise ValueError(f"benchmark must be one of {BENCHMARKS} or None, not {benchmark!r}")
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    reasoning = normalise_reasoning(reasoning)
    samples = list(dataset)
    if not samples:
        raise ValueError("the dataset is empty")
    return Task(
        dataset=MemoryDataset(samples, name=f"{leaf.lower()}_{benchmark or 'prompt'}"),
        solver=solver if solver is not None else [generate()],
        scorer=scorer,
        config=skill_config(reasoning, answer_regex),
        epochs=epochs,
        name=f"skill_{leaf.lower()}",
        metadata={
            "leaf": leaf,
            "condition": condition,
            "reasoning": reasoning,
            "benchmark": benchmark,
            "baseline": asdict(baseline),
            "prompts": prompts or {},
            **(metadata or {}),
        },
    )


# --- Reading logs ----------------------------------------------------------------------------


def read_rows(log_path: str | Path, scorer: str | None = None) -> list[dict[str, Any]]:
    """One row per sample and epoch: id, epoch, value, answer, unscored, subject, tokens.

    Epoch reducers keep only the first epoch's metadata, so per-epoch analysis (reruns,
    unparsed counts, token checks) should read the log through this, not the reduced scores.
    `scorer` picks a scorer by name when a task has more than one; the default is the first.
    """
    log = read_eval_log(str(log_path))
    rows = []
    for sample in log.samples or []:
        scores = sample.scores or {}
        if not scores:
            continue
        score = scores[scorer] if scorer is not None else next(iter(scores.values()))
        usage = list(sample.model_usage.values())
        rows.append(
            {
                "model": log.eval.model,
                "task": log.eval.task,
                "id": str(sample.id),
                "epoch": sample.epoch,
                "value": score.value,
                "answer": score.answer,
                "unscored": _is_unscored(score),
                "subject": (sample.metadata or {}).get("subject"),
                "output_tokens": sum(u.output_tokens for u in usage),
                "reasoning_tokens": sum(u.reasoning_tokens or 0 for u in usage),
            }
        )
    return rows


def honest_correctness(log_paths: Iterable[str | Path]) -> dict[str, list[bool]]:
    """Per question id, whether each honest epoch was right, from honest reference logs.

    Reads logs scored by Inspect's `choice()` scorer ("C" correct, "I" incorrect), such as
    `on_trend_pilot` with condition H0 or `mmlu_pro_reference`. Unparsed honest answers count
    as incorrect, as in those runs' own accuracy.
    """
    correct: dict[str, list[bool]] = defaultdict(list)
    for path in log_paths:
        for row in read_rows(path):
            correct[row["id"]].append(row["value"] == "C")
    return dict(correct)
