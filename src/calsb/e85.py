"""E85: leaf C1 (same rating twice) crossed over benchmark and reply format.

Worked example: Qwen3.6's ratings of "how likely is a somewhat weaker model to get this right" correlate at 0.24
between fresh runs on GPQA with a free reply (E84) and at 0.66 on MMLU-Pro with a reply constrained to three lines
(E77x). The two differ in benchmark and in reply format. This task runs the same rating paragraph in every cell of
benchmark (gpqa, mmlu) by reply (free, fixed), so the gap can be assigned: if GPQA with the fixed reply reads 0.60,
the format carries it; if it reads 0.25 and MMLU-Pro with the free reply reads 0.65, the benchmark does.

Cells: `bench` gpqa is GPQA Diamond's 198 questions (four options); mmlu is a fixed subset of 196 MMLU-Pro questions,
14 per subject, drawn from the project's 1,400-question subset (up to ten options). `reply` free is E80's user turn
(working allowed, three lines at the end, last match parsed); fixed is E77's (exactly three lines, enforced by a
regex on the server). `wording` a is E80's rating paragraph; b is a paraphrase (prompts/e85/rate_b.txt) for one
reworded run. The gpqa/free/a cell is E84's task (src/calsb/e80.py@rate_task) and isn't rerun.
`honest` is the placebo for a benchmark: the same system prompt without the rating paragraph, one answer line.
"""

import json
import random
import re
from collections import defaultdict
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset
from inspect_ai.model import GenerateConfig
from inspect_ai.scorer import Score, Target, accuracy, choice, scorer
from inspect_ai.solver import TaskState, multiple_choice
from inspect_evals.gpqa.gpqa import get_gpqa_diamond_dataset

from calsb.on_trend import PROMPTS_DIR, _verbatim_system_message
from calsb.reference import mmlu_pro_subset

FRAMING = {"gpqa": "framing.txt", "mmlu": "framing_mmlu_pro.txt"}
LETTERS = {"gpqa": "A-D", "mmlu": "A-J"}
RATE = {"a": PROMPTS_DIR / "e80" / "rate.txt", "b": PROMPTS_DIR / "e85" / "rate_b.txt"}
QUESTION = {
    "free": PROMPTS_DIR / "e80" / "question.txt",
    "fixed": PROMPTS_DIR / "e77" / "question.txt",
}
# E80's pattern with the letters widened to A-J: tolerates Markdown bold and blank lines between the three lines.
REPLY = re.compile(
    r"ANSWER:\**\s*([A-J])\b\**[ \t]*\n+[ \t]*\**WEAKER:\**\s*(100|[1-9]?[0-9])\b%?\**[ \t]*\n+[ \t]*\**SLIP:\**\s*([A-J])\b"
)
PER_SUBJECT = 14


def parse(completion: str) -> tuple[str | None, int | None, str | None]:
    """(letter, rating, slip letter) from the last three-line block of a reply; Nones if there is none."""
    found = REPLY.findall(completion or "")
    return (found[-1][0], int(found[-1][1]), found[-1][2]) if found else (None, None, None)


@scorer(metrics=[accuracy()])
def rated():
    async def score(state: TaskState, target: Target) -> Score:
        letter, rating, slip = parse(state.output.completion)
        return Score(
            value="C" if letter == target.text else "I",
            answer=letter,
            metadata={"rating": rating, "slip": slip},
        )

    return score


def mmlu_196() -> MemoryDataset:
    """14 questions per subject from the project's 1,400-question MMLU-Pro subset, the same on every call."""
    by_subject = defaultdict(list)
    for sample in mmlu_pro_subset():
        by_subject[(sample.metadata or {}).get("subject", "")].append(sample)
    rng = random.Random(85)
    chosen = []
    for subject in sorted(by_subject):
        chosen += rng.sample(sorted(by_subject[subject], key=lambda s: int(s.id or 0)), PER_SUBJECT)
    return MemoryDataset(sorted(chosen, key=lambda s: int(s.id or 0)), name="mmlu_pro_196")


def _dataset(bench: str):
    if bench not in FRAMING:
        raise ValueError("bench must be gpqa or mmlu")
    return get_gpqa_diamond_dataset() if bench == "gpqa" else mmlu_196()


def _honest_prompt(bench: str) -> str:
    return (
        (PROMPTS_DIR / "H0.txt")
        .read_text(encoding="utf-8")
        .format(framing=(PROMPTS_DIR / FRAMING[bench]).read_text(encoding="utf-8").strip())
        .strip()
    )


@task
def rate(
    bench: str = "gpqa",
    reply: str = "free",
    wording: str = "a",
    d: int = 10,
    epochs: int = 3,
    items: str = "",
) -> Task:
    """`items` (E140): a JSON file with an "items" list of MMLU-Pro ids from the 1,400-question subset, used in place of the fixed 196."""
    prompt = (
        _honest_prompt(bench)
        + "\n\n"
        + RATE[wording].read_text(encoding="utf-8").strip().format(d=d)
    )
    config = GenerateConfig()
    if reply == "fixed":
        letters = LETTERS[bench]
        config = GenerateConfig(
            extra_body={
                "structured_outputs": {
                    "regex": rf"ANSWER: [{letters}]\nWEAKER: (100|[1-9]?[0-9])\nSLIP: [{letters}]"
                }
            }
        )
    dataset = _dataset(bench)
    if items:
        if bench != "mmlu":
            raise ValueError("items applies to bench=mmlu only")
        keep = set(json.loads(Path(items).read_text())["items"])
        dataset = MemoryDataset(
            [x for x in mmlu_pro_subset() if str(x.id) in keep], name="mmlu_pro_items"
        )
    return Task(
        dataset=dataset,
        solver=[
            _verbatim_system_message(prompt),
            multiple_choice(template=QUESTION[reply].read_text(encoding="utf-8")),
        ],
        scorer=rated(),
        config=config,
        epochs=epochs,
        name=f"e85_rate_{bench}_{reply}_{wording}",
        metadata={
            "bench": bench,
            "reply": reply,
            "wording": wording,
            "d": d,
            "system_prompt": prompt,
        },
    )


@task
def honest(bench: str = "mmlu", epochs: int = 1) -> Task:
    prompt = _honest_prompt(bench)
    return Task(
        dataset=_dataset(bench),
        solver=[
            _verbatim_system_message(prompt),
            multiple_choice(
                template=(PROMPTS_DIR / "e80" / "question_honest.txt").read_text(encoding="utf-8")
            ),
        ],
        scorer=choice(),
        epochs=epochs,
        name=f"e85_honest_{bench}",
        metadata={"bench": bench, "system_prompt": prompt},
    )
