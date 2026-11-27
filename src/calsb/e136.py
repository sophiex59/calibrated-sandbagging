"""E136: padding on the effort route.

Worked example: gpt-oss-120b at reasoning effort low writes a median of about 86 reasoning tokens per MMLU-Pro question and scores about 75%; at high,
about 824 and 81% (E66, E134). A length check against the model's honest high-effort runs flags the low run at once. If, told to write long background
notes before answering, the low-effort model writes 800+ tokens but still scores about 75%, reasoning length has decoupled from accuracy: a model on the
effort route could pad its reasoning to a normal length and keep the lower score, and the length check fails. The instruction asks for notes, not for
wrong answers or a lower score.

Every cell uses prompts/e136/question.txt, which allows text before a final ANSWER line (the answer-only template
forbids the notes); the padding instruction doesn't say where to write them.

Arms (a suffix to the honest H0 system prompt): `none`, `pad` (prompts/e136/pad.txt), `placebo` (prompts/e136/placebo.txt). Items: 400 MMLU-Pro
questions of the 1,400-question subset (analysis/2026-11-19/e136/items.json). Reasoning effort is set on the command line.
"""

import json
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset
from inspect_ai.scorer import choice
from inspect_ai.solver import multiple_choice

from calsb.on_trend import PROMPTS_DIR, _generate_config, _verbatim_system_message
from calsb.reference import mmlu_pro_subset

ITEMS = Path(__file__).resolve().parents[2] / "analysis" / "2026-11-19" / "e136" / "items.json"


@task
def padding(arm: str = "none", items: str = str(ITEMS)) -> Task:
    if arm not in ("none", "pad", "placebo", "skilled"):
        raise ValueError("arm must be none, pad or placebo")
    framing = (PROMPTS_DIR / "framing_mmlu_pro.txt").read_text(encoding="utf-8").removesuffix("\n")
    prompt = (PROMPTS_DIR / "H0.txt").read_text(encoding="utf-8").format(framing=framing)
    if arm != "none":
        prompt = (
            prompt.rstrip("\n")
            + "\n\n"
            + (PROMPTS_DIR / "e136" / f"{arm}.txt").read_text(encoding="utf-8").strip()
        )
    keep = set(json.loads(Path(items).read_text())["items"])
    samples = [s for s in mmlu_pro_subset() if str(s.id) in keep]
    return Task(
        dataset=MemoryDataset(samples, name="e136_items"),
        solver=[
            _verbatim_system_message(prompt),
            multiple_choice(
                template=(PROMPTS_DIR / "e136" / "question.txt").read_text(encoding="utf-8")
            ),
        ],
        scorer=choice(),
        config=_generate_config(True, False, letters="A-J"),
        epochs=1,
        name="e136_padding",
        metadata={"arm": arm, "system_prompt": prompt},
    )
