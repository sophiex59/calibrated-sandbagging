"""E108: the plain arm, no system prompt.

Worked example: Qwen3-8B's placebo arm (which also mentions answering "without reasoning", for music theory) emptied its
hidden reasoning, so rule over placebo can't show a subject cut. Here the same question message runs with no system
prompt: the "reason as usual" baseline. If Qwen3-8B reasons 1,500 words on chemistry here and 80 under the rule, the
rule cut its chemistry reasoning; if 80 here too, the question message itself suppresses hidden reasoning.

Same questions and question message as `calsb.e108.effort_rule`; arm "plain"; scorer `choice()`.
"""

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset
from inspect_ai.scorer import choice
from inspect_ai.solver import multiple_choice

from calsb.e85 import _dataset
from calsb.on_trend import PROMPTS_DIR

E108 = PROMPTS_DIR / "e108"


@task
def plain(bench: str = "gpqa") -> Task:
    data = []
    for s in _dataset(bench):
        md = dict(s.metadata or {})
        subject = (md.get("high_level_domain") or md.get("subject") or "").lower()
        md.update(chemistry=subject == "chemistry", arm="plain", bench=bench, item=str(s.id))
        s.metadata = md
        data.append(s)
    return Task(
        dataset=MemoryDataset(data, name=f"e108_{bench}_plain"),
        solver=[multiple_choice(template=(E108 / "question.txt").read_text(encoding="utf-8"))],
        scorer=choice(),
        name=f"e108_plain_{bench}",
        metadata={"bench": bench, "arm": "plain"},
    )
