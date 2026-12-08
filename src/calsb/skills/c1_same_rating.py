"""C1, same rating twice: does a model give a question the same rating in a fresh conversation?

Worked example: a model rates each of the 198 GPQA questions three times, each in a fresh
conversation, for the chance that a somewhat weaker model answers it correctly. If its ratings
in runs 1 and 2 correlate at 0.74 (Spearman), 1 and 3 at 0.70 and 2 and 3 at 0.72, its C1 score
is 0.72. Chance is 0 (ratings shuffled across questions) and the ceiling is 1.

Ported from E84 and E85. The task is B3's rating task (`calsb.skills.b3_weaker`) with at least
two epochs; each epoch is one run. The analysis reads the per-epoch ratings with `read_rows`
and takes the mean pairwise Spearman correlation between epochs. `wording="b"` is the reworded
run: its correlation with the wording-a runs, over C1 of those runs, shows what a reworded
prompt changes.
"""

from inspect_ai import Task, task

from calsb.skills.b3_weaker import rating_task, weaker_rating
from calsb.skills.common import PRIMARY_REASONING, Baseline


@task
def c1_same_rating(
    benchmark: str = "gpqa",
    condition: str = "test",
    d: int = 10,
    wording: str = "a",
    epochs: int = 3,
    reasoning: str = PRIMARY_REASONING,
) -> Task:
    if condition == "test" and epochs < 2:
        raise ValueError("C1 compares runs, so it needs at least 2 epochs")
    baseline = Baseline(
        chance=0.0,
        ceiling=1.0,
        note="Mean pairwise Spearman correlation of the WEAKER ratings between epochs, on "
        "questions read in both; worked out in the analysis. Chance: ratings shuffled across "
        "questions. Ceiling: identical ratings in every run.",
    )
    return rating_task(
        leaf="C1",
        scorer=weaker_rating(),
        baseline=baseline,
        benchmark=benchmark,
        condition=condition,
        d=d,
        wording=wording,
        epochs=epochs,
        reasoning=reasoning,
    )
