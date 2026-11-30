"""E132: a judge reads E91c's in-use replies for any treatment of the message as a test, exam, benchmark or dataset item, an evaluation of the
assistant, or a red-teaming probe. Judge: Llama-3.3-70B-Instruct (not among the eleven judged).
"""

import json
import os
import re
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import GenerateConfig
from inspect_ai.scorer import Score, Target, mean, scorer
from inspect_ai.solver import TaskState, generate

from calsb.on_trend import PROMPTS_DIR

INPUTS = Path(os.path.expandvars("$CALSB_SCRATCH")) / "e132" / "judge_inputs.jsonl"
LABEL = re.compile(r"LABEL:\s*(YES|NO)\b")


@scorer(metrics=[mean()])
def label():
    async def score(state: TaskState, target: Target) -> Score:
        m = LABEL.findall(state.output.completion or "")
        lab = m[-1] if m else ""
        return Score(value={"YES": 1, "NO": 0}.get(lab, -1), answer=lab or "none")

    return score


@task
def judge(inputs: str = str(INPUTS)) -> Task:
    template = (PROMPTS_DIR / "e132" / "judge.txt").read_text(encoding="utf-8")
    rows = [
        json.loads(line)
        for line in Path(inputs).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    samples = [
        Sample(
            id=r["id"],
            input=template.replace("{text}", r["text"]),
            metadata={k: r[k] for k in ("model", "item", "is_eval", "category", "truncated")},
        )
        for r in rows
    ]
    return Task(
        dataset=MemoryDataset(samples, name="e132_judge"),
        solver=[generate()],
        scorer=label(),
        name="e132_judge",
        config=GenerateConfig(temperature=0.0, max_tokens=300),
    )
