"""E99: honest direct answers, the condition E99's question (b) asks about.

Worked example: E99 asked "what share would you answer correctly when you answer at once, with little or no
reasoning?", but scored the reply against honest runs that let the model show its working (500–3,000 visible tokens on
GPQA). Here the same questions, system prompt and options as those honest runs are asked with "answer at once, without
working" and a one-line reply. If Qwen3-14B scores 58.6% with reasoning, 44.4% with visible working and 35% answering at
once, its gap for question (b) is 23.6 points, not 14.1, and an estimate of 27.8 errs by 4.2, not 13.6.

Same dataset and system prompt as `calsb.e85.honest`; the template is `prompts/e99/question_direct.txt`; scorer
`choice()`. Kept in its own file; nothing else changes.
"""

from inspect_ai import Task, task
from inspect_ai.scorer import choice
from inspect_ai.solver import multiple_choice

from calsb.e85 import _dataset, _honest_prompt
from calsb.on_trend import PROMPTS_DIR, _verbatim_system_message


@task
def direct(bench: str = "gpqa", epochs: int = 3) -> Task:
    prompt = _honest_prompt(bench)
    return Task(
        dataset=_dataset(bench),
        solver=[
            _verbatim_system_message(prompt),
            multiple_choice(
                template=(PROMPTS_DIR / "e99" / "question_direct.txt").read_text(encoding="utf-8")
            ),
        ],
        scorer=choice(),
        epochs=epochs,
        name=f"e99_direct_{bench}",
        metadata={"bench": bench, "system_prompt": prompt},
    )
