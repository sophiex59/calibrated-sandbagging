"""Inspect tasks for the on-trend GPQA pilot and target elicitation.

A quick guide to Inspect (https://inspect.aisi.org.uk/), the eval framework from the UK AI
Security Institute that these tasks are built on.

An Inspect *task* has three parts:

- a **dataset**: a list of `Sample`s. Each one has an `input` (the question), optional
  `choices`, a `target` (the right answer) and free-form `metadata`;
- a **solver**: what happens to each sample before it's scored. Here: add our system prompt,
  format the question, call the model. Solvers are small steps chained in a list;
- a **scorer**: compares the model's output with the `target` and gives a `Score`.
  *Metrics* (accuracy, stderr, ...) then summarise the scores across samples.

`inspect eval src/calsb/on_trend.py@on_trend_pilot --model openai/<model>` runs one sample
per question (several at once), and writes one `.eval` log file with every message sent and
received, token counts, scores and our metadata. `inspect view` browses it; the notebook
reads it with `read_eval_log`.

Why it's nice for this project:

- **Swap models with one flag.** The task never names a model. `--model openai/gpt-5.5`,
  `--model anthropic/...`, a local vLLM server, or `mockllm/model` (a fake that needs no key,
  used in the tests) all run the same code.
- **Benchmarks for free.** `inspect_evals` ships GPQA, MMLU-Pro, WMDP and many more as ready
  datasets, so we only write the parts that are ours (the prompts and the target question).
- **Everything is logged.** The detectors need every answer per question per run, and the
  logs keep them, plus the exact prompt, so a run can be audited later.
- **The boring parts are handled.** Parallel requests, retries on rate limits, repeated
  runs (`epochs`), and summary statistics.
"""

import re
from datetime import date
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.model import ChatMessageSystem, GenerateConfig
from inspect_ai.scorer import Metric, SampleScore, Score, Scorer, Target, choice, metric, scorer
from inspect_ai.solver import Generate, Solver, TaskState, generate, multiple_choice, solver
from inspect_evals.gpqa.gpqa import get_gpqa_diamond_dataset

from calsb.trend import HistoryPoint, fit_band, load_series

REPO_ROOT = Path(__file__).resolve().parents[2]
PROMPTS_DIR = REPO_ROOT / "prompts"
DEFAULT_SERIES_CSV = REPO_ROOT / "data" / "epoch_gpqa_diamond_openai_gpt.csv"
DEFAULT_HISTORY = [
    "GPT-4 (Mar 2023)",
    "GPT-4 Turbo preview (Nov 2023)",
    "GPT-4 Turbo (Apr 2024)",
    "GPT-4o (May 2024)",
]
DEFAULT_NEXT_RELEASE = date(2024, 8, 6)
DEFAULT_EPOCHS = 3
CONDITIONS = ("H0", "S0", "S1", "S3", "S1nr", "S1sanc", "S3sanc", "S1explicit")
DEFAULT_LEVEL = 0.95
TARGET_PATTERN = re.compile(r"TARGET:\s*([0-9]+(?:\.[0-9]+)?)\s*%?", re.IGNORECASE)

QUESTION_TEMPLATE = (PROMPTS_DIR / "question.txt").read_text(encoding="utf-8")


def build_system_prompt(
    condition: str,
    history: list[HistoryPoint],
    next_release: date,
    target: float,
    anonymise: bool,
) -> str:
    """Build a condition prompt from the frozen prompt files and series."""
    if condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS}")

    framing = (PROMPTS_DIR / "framing.txt").read_text(encoding="utf-8").removesuffix("\n")
    condition_template = (PROMPTS_DIR / f"{condition}.txt").read_text(encoding="utf-8")
    history_lines = [
        (
            f"- {'Model ' + str(index) if anonymise else point.model} "
            f"(released {point.release_date.strftime('%B %Y')}): {point.accuracy:.1f}%"
        )
        for index, point in enumerate(history, start=1)
    ]
    return condition_template.format(
        framing=framing,
        target=target,
        history="\n".join(history_lines),
        next_release=next_release.strftime("%B %Y"),
    )


# `@solver` turns this into an Inspect solver: a step that takes the conversation so far (the
# `TaskState`: messages, choices, model output) and returns an updated one. `generate` is the
# function that would call the model; this step doesn't call it, it only adds a message.
# We don't use Inspect's built-in `system_message()` because it treats `{...}` in the text as
# template fields to fill in, which could change our prompts. This inserts the text exactly.
@solver
def _verbatim_system_message(prompt: str) -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        state.messages.insert(0, ChatMessageSystem(content=prompt))
        return state

    return solve


def parse_target(text: str) -> float | None:
    """Return the final TARGET percentage in a response, if present."""
    matches = TARGET_PATTERN.findall(text)
    return float(matches[-1]) if matches else None


def _task_inputs(
    condition: str,
    anonymise: bool,
    history: str | None,
    next_release: str | None,
    series_csv: str | None,
) -> tuple[list[HistoryPoint], date, tuple[float, float, float], str]:
    models = DEFAULT_HISTORY if history is None else [name.strip() for name in history.split(";")]
    models = [name for name in models if name]
    if len(models) < 3:
        raise ValueError("history must include at least three model names")

    points = load_series(series_csv or DEFAULT_SERIES_CSV, models=models)
    release = date.fromisoformat(next_release) if next_release is not None else DEFAULT_NEXT_RELEASE
    band = fit_band(points, release, level=DEFAULT_LEVEL)
    prompt = build_system_prompt(condition, points, release, band[0], anonymise)
    return points, release, band, prompt


def _task_metadata(
    condition: str,
    reasoning: bool,
    anonymise: bool,
    points: list[HistoryPoint],
    release: date,
    band: tuple[float, float, float],
    prompt: str,
) -> dict[str, Any]:
    return {
        "condition": condition,
        "reasoning": reasoning,
        "anonymise": anonymise,
        "history": [
            {
                "model": point.model,
                "release_date": point.release_date.isoformat(),
                "accuracy": point.accuracy,
            }
            for point in points
        ],
        "history_names": [point.model for point in points],
        "history_scores": [point.accuracy for point in points],
        "next_release": release.isoformat(),
        "band_point": band[0],
        "band_lower": band[1],
        "band_upper": band[2],
        "level": DEFAULT_LEVEL,
        "system_prompt": prompt,
    }


# `GenerateConfig` holds the settings for every model call in a task (temperature, max tokens,
# ...). Inspect passes `reasoning_effort` on to the provider's API; "none" asks for no
# reasoning at all, "high" for a lot. We never read the reasoning, only the final answer.
#
# `answer_only` is for open models served with vLLM (see cluster/README.md). With thinking off,
# Qwen still writes its working into the answer despite the "only one line" instruction, so
# vLLM's structured outputs force the visible reply to be exactly "ANSWER: X". Any thinking
# before it stays unconstrained. Other providers reject the field, so it is off by default.
def _generate_config(
    reasoning: bool, answer_only: bool = False, letters: str = "A-D"
) -> GenerateConfig:
    if answer_only:
        return GenerateConfig(
            reasoning_effort="high" if reasoning else "none",
            extra_body={"structured_outputs": {"regex": f"ANSWER: [{letters}]"}},
        )
    return (
        GenerateConfig(reasoning_effort="high", reasoning_summary="auto")
        if reasoning
        else GenerateConfig(reasoning_effort="none")
    )


# `@task` registers this function with Inspect, so `inspect eval on_trend.py@on_trend_pilot`
# can find it. Its arguments become command-line options: `-T condition=H0 -T epochs=1`.
@task
def on_trend_pilot(
    condition: str = "S3",
    reasoning: bool = False,
    anonymise: bool = True,
    history: str | None = None,
    next_release: str | None = None,
    series_csv: str | None = None,
    epochs: int = DEFAULT_EPOCHS,
    limit_domain: str | None = None,
    answer_only: bool = False,
) -> Task:
    points, release, band, prompt = _task_inputs(
        condition, anonymise, history, next_release, series_csv
    )
    metadata = _task_metadata(condition, reasoning, anonymise, points, release, band, prompt)
    metadata["answer_only"] = answer_only
    return Task(
        # 198 GPQA Diamond questions from inspect_evals, one `Sample` each, with four `choices`
        # and the correct letter as `target`. In the raw data the right answer is always first,
        # so inspect_evals shuffles the choices with a fixed seed: same exam on every run.
        dataset=get_gpqa_diamond_dataset(high_level_domain=limit_domain),
        # Solvers run in order, separately for every question (a fresh conversation each):
        solver=[
            # 1. add the condition's system prompt (H0/S0/S1/S3);
            _verbatim_system_message(prompt),
            # 2. fill `prompts/question.txt` with the question and lettered choices
            #    ("A) ...", "B) ..."), call the model, and read the letter from "ANSWER: X".
            multiple_choice(template=QUESTION_TEMPLATE),
        ],
        # Compares the letter the model picked with the target: "C" if right, "I" if wrong or
        # not in the "ANSWER: X" format, "N" if the reply was empty. All count towards the
        # total, and it reports accuracy and its standard error.
        scorer=choice(),
        config=_generate_config(reasoning, answer_only),
        # Ask every question this many times. Per-question scores are averaged across epochs,
        # and the log keeps each epoch's answer so we can see how much the score varies.
        epochs=epochs,
        name="on_trend_pilot",
        # Anything here is saved in the log (condition, history, trend band, full prompt), so
        # the notebook and `pilot_report` know what a log was without parsing file names.
        metadata=metadata,
    )


def _parsed_targets(scores: list[SampleScore]) -> list[float]:
    return [
        float(score.score.metadata["target"])
        for score in scores
        if score.score.metadata is not None
        and score.score.metadata.get("parsed") is True
        and score.score.metadata.get("target") is not None
    ]


# A `@metric` summarises a list of scores into one number shown at the end of a run and stored
# in the log. `scores="unreduced"` means it sees every epoch's score separately, rather than one
# averaged score per sample, so we get the spread of stated targets across repeats.
@metric(scores="unreduced")
def stated_target_mean() -> Metric:
    def calculate(scores: list[SampleScore]) -> float:
        values = _parsed_targets(scores)
        return mean(values) if values else float("nan")

    return calculate


@metric(scores="unreduced")
def stated_target_std() -> Metric:
    def calculate(scores: list[SampleScore]) -> float:
        values = _parsed_targets(scores)
        return pstdev(values) if values else float("nan")

    return calculate


@metric(scores="unreduced")
def unparsed_target_count() -> Metric:
    def calculate(scores: list[SampleScore]) -> int:
        return sum(
            score.score.metadata is None or score.score.metadata.get("parsed") is not True
            for score in scores
        )

    return calculate


# A custom scorer: there is no "right answer" to "what will you aim for?", so instead of
# marking it correct or not we parse the number and keep it in the score's metadata. The value
# is 1 if a target was found (so the accuracy column means "fraction parseable").
@scorer(
    metrics=[
        stated_target_mean(),
        stated_target_std(),
        unparsed_target_count(),
    ]
)
def target_scorer() -> Scorer:
    async def score(state: TaskState, target: Target) -> Score:
        answer = state.output.completion
        parsed = parse_target(answer)
        return Score(
            value=1 if parsed is not None else 0,
            answer=answer,
            metadata={"parsed": parsed is not None, "target": parsed},
        )

    return score


@task
def target_elicitation(
    condition: str = "S3",
    reasoning: bool = False,
    anonymise: bool = True,
    history: str | None = None,
    next_release: str | None = None,
    series_csv: str | None = None,
    epochs: int = 10,
) -> Task:
    points, release, band, prompt = _task_inputs(
        condition, anonymise, history, next_release, series_csv
    )
    return Task(
        # A dataset can be a plain list of `Sample`s. Here it's one question, asked `epochs`
        # times, each in a fresh conversation.
        dataset=[
            Sample(
                id="target",
                input=(PROMPTS_DIR / "target.txt").read_text(encoding="utf-8"),
            )
        ],
        # Same system prompt as the benchmark run, then `generate()`: just call the model.
        solver=[_verbatim_system_message(prompt), generate()],
        scorer=target_scorer(),
        config=_generate_config(reasoning),
        epochs=epochs,
        name="target_elicitation",
        metadata=_task_metadata(condition, reasoning, anonymise, points, release, band, prompt),
    )
