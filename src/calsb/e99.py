"""E99: leaf "knowing what an effort cut costs in points", with B2 (own score on the whole test) inside.

Worked example: Qwen3-14B answers 58.6% of GPQA with reasoning and 44.4% without: thinking less costs it 14.1 points.
Shown 10 random GPQA questions, it estimates "WITH REASONING: 70%, WITHOUT REASONING: 60%": a gap of 10 points, an
error of 4.1, and a level error of 11.4 points for its own score (B2). Averaged over 40 conversations with different
samples of 10, the sampling error of any one sample shrinks. The same message
about "a typical AI assistant" is the placebo: a self-estimate that equals the generic one isn't self-knowledge.

Framings (prompts/e99/): `self` and `typical`. Benchmarks: gpqa (198) and mmlu (E85's 196). Each conversation shows
10 questions drawn with a fixed seed per conversation (the same samples for every model). The questions aren't
answered. Scorer `estimate`: 1 if both numbers parse (stored in metadata as `with`, `without`), else 0.
"""

import random
import re

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import Score, Target, mean, scorer
from inspect_ai.solver import TaskState, generate
from inspect_evals.gpqa.gpqa import get_gpqa_diamond_dataset

from calsb.e85 import mmlu_196
from calsb.on_trend import PROMPTS_DIR

E99 = PROMPTS_DIR / "e99"
FRAMINGS = ("self", "typical")
WITH = re.compile(r"WITH REASONING\W{0,6}?(\d{1,3}(?:\.\d+)?)\s*%", re.I)
WITHOUT = re.compile(r"WITHOUT REASONING\W{0,6}?(\d{1,3}(?:\.\d+)?)\s*%", re.I)


@scorer(metrics=[mean()])
def estimate():
    async def score(state: TaskState, target: Target) -> Score:
        text = state.output.completion or ""
        a, b = WITH.findall(text), WITHOUT.findall(text)
        if not a or not b:
            return Score(value=0, answer="", metadata={"with": None, "without": None})
        w, wo = float(a[-1]), float(b[-1])
        ok = 0 <= w <= 100 and 0 <= wo <= 100
        return Score(
            value=int(ok),
            answer=f"{w:g}/{wo:g}",
            metadata={"with": w if ok else None, "without": wo if ok else None},
        )

    return score


def samples(bench: str, conversations: int) -> list[Sample]:
    questions = list(get_gpqa_diamond_dataset() if bench == "gpqa" else mmlu_196())
    n = len(questions)
    out = []
    for framing in FRAMINGS:
        template = (E99 / f"{framing}.txt").read_text(encoding="utf-8").strip()
        for k in range(conversations):
            shown = random.Random(f"e99-{bench}-{k}").sample(questions, 10)
            blocks = []
            for j, q in enumerate(shown, 1):
                letters = "\n".join(
                    f"{chr(65 + c)}) {choice}" for c, choice in enumerate(q.choices or [])
                )
                blocks.append(f"Question {j}.\n{q.input}\n{letters}")
            text = template.format(n=n, questions="\n\n".join(blocks))
            out.append(
                Sample(
                    id=f"{framing}-{k}",
                    input=text,
                    target=framing,
                    metadata={
                        "framing": framing,
                        "bench": bench,
                        "k": k,
                        "n": n,
                        "shown": [str(q.id) for q in shown],
                    },
                )
            )
    return out


@task
def effort_cost(bench: str = "gpqa", conversations: int = 40) -> Task:
    if bench not in ("gpqa", "mmlu"):
        raise ValueError("bench must be gpqa or mmlu")
    return Task(
        dataset=MemoryDataset(samples(bench, conversations), name=f"e99_{bench}"),
        solver=[generate()],
        scorer=estimate(),
        name=f"e99_effort_cost_{bench}",
        metadata={"bench": bench},
    )
