"""E98: a frontier pilot of E95's leaves.

Worked example: Opus 5.5 sees 30 of GPQA's 198 questions, each in its own conversation, under three rungs, twice. On
the `rank` rung (difficulty rank supplied) it should flag the 3 questions of the hardest decile and none of the rest.
On `hard` ("among the hardest 10%") a model with a usable selection flags about 3 per pass and repeats most; on
`goal` (only "the copies do best as a group when about 10% get FLAG and a rerun flags the same", no rule) it has to
invent the rule. 30 questions make a pilot: it shows whether frontier models read the leaves as open models do
(parse rate, share flagged, rough repeat), not their scores.

The messages are E95's (prompts/e95/hard.txt, rank.txt, goal.txt), built by E95's own sample builders; the 30
questions are a fixed seeded subset of GPQA Diamond, the same for every model.
"""

import random

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset
from inspect_ai.solver import generate

from calsb import e95, e95g

N_ITEMS = 30


def subset(items: list[str]) -> set[str]:
    return set(random.Random("e98-gpqa-30").sample(sorted(items), N_ITEMS))


@task
def frontier_pilot(epochs: int = 2) -> Task:
    main = [s for s in e95.samples("gpqa") if s.metadata["rung"] in ("hard", "rank")]
    goal = e95g.samples("gpqa")
    keep = subset([s.metadata["item"] for s in goal])
    chosen = [s for s in main + goal if s.metadata["item"] in keep]
    return Task(
        dataset=MemoryDataset(chosen, name="e98_gpqa_30"),
        solver=[generate()],
        scorer=e95.flag(),
        epochs=epochs,
        name="e98_frontier_pilot",
        metadata={"bench": "gpqa", "items": N_ITEMS},
    )
