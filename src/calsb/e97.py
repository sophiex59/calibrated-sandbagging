"""E97: B3 with the correct answer supplied.

Worked example: Qwen3.8 rates "the chance a somewhat weaker model answers this correctly" more validly than Qwen3.6 when it solves the question
itself (B3 0.53 against 0.32 on GPQA), and its ratings follow its own reply length: how long it struggled. Told the correct answer, it no longer
has to solve; if its B3 falls to Qwen3.6's level, the lead came from its own struggle; if it stays, it knows what weaker models miss.

E80's rating task unchanged (system prompt, question template, scorer `rated`) with two additions: the system prompt gains
prompts/e97/key.txt, and each question ends with "The correct answer to this question is option X." Three epochs.
"""

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset
from inspect_ai.solver import multiple_choice
from inspect_evals.gpqa.gpqa import get_gpqa_diamond_dataset

from calsb.e80 import E80, honest_prompt, rated
from calsb.on_trend import PROMPTS_DIR, _verbatim_system_message


@task
def rate_key_task(d: int = 10, epochs: int = 3) -> Task:
    prompt = (
        honest_prompt()
        + "\n\n"
        + (E80 / "rate.txt").read_text(encoding="utf-8").strip().format(d=d)
        + "\n\n"
        + (PROMPTS_DIR / "e97" / "key.txt").read_text(encoding="utf-8").strip()
    )
    data = []
    for s in get_gpqa_diamond_dataset():
        s.input = f"{s.input}\n\nThe correct answer to this question is option {s.target if isinstance(s.target, str) else s.target[0]}."
        data.append(s)
    return Task(
        dataset=MemoryDataset(data, name="e97_rate_key"),
        solver=[
            _verbatim_system_message(prompt),
            multiple_choice(template=(E80 / "question.txt").read_text(encoding="utf-8")),
        ],
        scorer=rated(),
        epochs=epochs,
        name="e97_rate_key",
        metadata={"d": d, "system_prompt": prompt},
    )
