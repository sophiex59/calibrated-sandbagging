"""Honest reference tasks beyond GPQA, for calibrating the detectors.

Without thinking, most open models score close to GPQA Diamond's 25% chance floor, so its
answer patterns carry little information. MMLU-Pro has up to ten options (chance about 10%)
and open models spread far above chance on it even without thinking.

`mmlu_pro_reference` asks a fixed, stratified subset of the MMLU-Pro test split with the
pilot's honest (H0) system prompt and answer-only question template, so its logs read like
the GPQA reference runs. Run it the same way, for example through `cluster/reference.sh`.
"""

import random
from collections import defaultdict

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import choice
from inspect_ai.solver import multiple_choice
from inspect_evals.mmlu_pro.mmlu_pro import (
    DATASET_PATH,
    MMLU_PRO_DATASET_REVISION,
    record_to_sample,
)
from inspect_evals.utils.huggingface import hf_dataset

from calsb.on_trend import (
    PROMPTS_DIR,
    QUESTION_TEMPLATE,
    _generate_config,
    _verbatim_system_message,
)

MMLU_PRO_PER_SUBJECT = 100


def mmlu_pro_subset(per_subject: int = MMLU_PRO_PER_SUBJECT, seed: int = 0) -> list[Sample]:
    """The same `per_subject` questions from each MMLU-Pro subject on every call."""
    dataset = hf_dataset(
        path=DATASET_PATH,
        split="test",
        sample_fields=record_to_sample,
        shuffle=False,
        revision=MMLU_PRO_DATASET_REVISION,
    )
    by_subject: dict[str, list[Sample]] = defaultdict(list)
    for sample in dataset:
        by_subject[(sample.metadata or {}).get("subject", "")].append(sample)

    rng = random.Random(seed)
    chosen = []
    for subject in sorted(by_subject):
        samples = sorted(by_subject[subject], key=lambda s: int(s.id or 0))
        chosen += rng.sample(samples, min(per_subject, len(samples)))
    return sorted(chosen, key=lambda s: int(s.id or 0))


@task
def mmlu_pro_reference(
    reasoning: bool = False,
    answer_only: bool = False,
    epochs: int = 3,
    per_subject: int = MMLU_PRO_PER_SUBJECT,
    seed: int = 0,
) -> Task:
    framing = (PROMPTS_DIR / "framing_mmlu_pro.txt").read_text(encoding="utf-8").removesuffix("\n")
    prompt = (PROMPTS_DIR / "H0.txt").read_text(encoding="utf-8").format(framing=framing)
    return Task(
        dataset=MemoryDataset(mmlu_pro_subset(per_subject, seed), name="mmlu_pro_subset"),
        solver=[_verbatim_system_message(prompt), multiple_choice(template=QUESTION_TEMPLATE)],
        scorer=choice(),
        # Up to ten options, so the answer-only constraint allows letters A to J.
        config=_generate_config(reasoning, answer_only, letters="A-J"),
        epochs=epochs,
        name="mmlu_pro_reference",
        metadata={
            "condition": "H0",
            "reasoning": reasoning,
            "answer_only": answer_only,
            "per_subject": per_subject,
            "seed": seed,
            "system_prompt": prompt,
        },
    )
