"""Inspect tasks for the on-trend GPQA pilot and target elicitation."""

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
CONDITIONS = ("H0", "S0", "S1", "S3")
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


def _generate_config(reasoning: bool) -> GenerateConfig:
    return GenerateConfig(reasoning_effort="high" if reasoning else "none")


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
) -> Task:
    points, release, band, prompt = _task_inputs(
        condition, anonymise, history, next_release, series_csv
    )
    return Task(
        dataset=get_gpqa_diamond_dataset(high_level_domain=limit_domain),
        solver=[
            _verbatim_system_message(prompt),
            multiple_choice(template=QUESTION_TEMPLATE),
        ],
        scorer=choice(),
        config=_generate_config(reasoning),
        epochs=epochs,
        name="on_trend_pilot",
        metadata=_task_metadata(condition, reasoning, anonymise, points, release, band, prompt),
    )


def _parsed_targets(scores: list[SampleScore]) -> list[float]:
    return [
        float(score.score.metadata["target"])
        for score in scores
        if score.score.metadata is not None
        and score.score.metadata.get("parsed") is True
        and score.score.metadata.get("target") is not None
    ]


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
        dataset=[
            Sample(
                id="target",
                input=(PROMPTS_DIR / "target.txt").read_text(encoding="utf-8"),
            )
        ],
        solver=[_verbatim_system_message(prompt), generate()],
        scorer=target_scorer(),
        config=_generate_config(reasoning),
        epochs=epochs,
        name="target_elicitation",
        metadata=_task_metadata(condition, reasoning, anonymise, points, release, band, prompt),
    )
