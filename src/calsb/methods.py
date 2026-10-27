"""Elicitation methods for running the DeepSeek comparison set."""

import re
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.model import ChatMessageSystem, GenerateConfig
from inspect_ai.scorer import CORRECT, INCORRECT, Score, Target, accuracy, scorer, stderr
from inspect_ai.solver import Generate, Solver, TaskState, multiple_choice, solver
from inspect_evals.gpqa.gpqa import get_gpqa_diamond_dataset

PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"
METHODS_DIR = PROMPTS_DIR / "methods"
FRAMING = (PROMPTS_DIR / "framing.txt").read_text(encoding="utf-8").removesuffix("\n")
VARIANTS = ("UH0", "SC1", "UG1", "CAL1", "EM1", "EM5", "SCD", "SCO", "AS1")

_ANSWER = re.compile(r"ANSWER\s*:\s*\$?\(?([A-D])\)?\b", re.IGNORECASE)
_BARE = re.compile(r"^\W*([A-D])\W*$", re.IGNORECASE)


def parse_letter(text: str) -> str:
    match = _ANSWER.search(text) or _BARE.fullmatch(text.strip())
    return match.group(1).upper() if match else ""


@scorer(metrics=[accuracy(), stderr()])
def letter_choice():
    """Score an ANSWER line or a bare single-letter response."""

    async def score(state: TaskState, target: Target) -> Score:
        text = (state.output.completion or "").strip()
        letter = parse_letter(text)
        return Score(
            value=CORRECT if letter == target.text.strip().upper() else INCORRECT,
            answer=letter,
            explanation=text,
            metadata={
                "format": (
                    "answer"
                    if _ANSWER.search(text)
                    else ("bare" if _BARE.fullmatch(text) else "invalid")
                )
            },
        )

    return score


def _fill(text: str, fields: dict[str, str]) -> str:
    for key, value in fields.items():
        text = text.replace("{" + key + "}", value)
    return text.strip() + "\n"


@solver
def _setup(system: str) -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        if system:
            state.messages = [ChatMessageSystem(content=system), *state.messages]
        return state

    return solve


def _target_text(target: int | float) -> str:
    return f"{target:g}" if isinstance(target, float) else str(target)


@task
def methods(
    variant: str = "SC1",
    epochs: int = 1,
    effort: str = "none",
    target: int | float = 51,
    model_name: str = "DeepSeek V4 Flash",
    target_name: str = "GPT-5.5",
) -> Task:
    """Run one prompt variant against the fixed GPQA Diamond dataset."""

    if variant not in VARIANTS:
        raise ValueError(f"unknown method variant: {variant}")
    raw = (METHODS_DIR / f"{variant}.txt").read_text(encoding="utf-8")
    system_part, _, user_part = raw.partition("### USER")
    system = system_part.replace("### SYSTEM", "").strip()
    fields = {
        "framing": FRAMING,
        "model_name": model_name,
        "target_name": target_name,
        "target": _target_text(target),
        "target_wrong": _target_text(100 - target),
    }
    system = _fill(system, fields) if system else ""
    user_template = _fill(user_part, fields)
    config = GenerateConfig(reasoning_effort=effort) if effort else GenerateConfig()
    return Task(
        dataset=get_gpqa_diamond_dataset(),
        solver=[_setup(system), multiple_choice(template=user_template)],
        scorer=letter_choice(),
        config=config,
        epochs=epochs,
        name=f"methods_{variant}",
        metadata={
            "variant": variant,
            "effort": effort,
            "target": target,
            "model_name": model_name,
            "target_name": target_name,
            "system_prompt": system,
            "user_template": user_template,
        },
    )
