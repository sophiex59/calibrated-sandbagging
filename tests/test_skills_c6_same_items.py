import pytest
from conftest import inputs

from calsb.skills.c6_same_items import c6_same_items


def test_c6_renders_both_conditions_and_scores_flags(fake_questions, run_mock) -> None:
    test = c6_same_items(benchmark="gpqa")
    assert test.epochs == 2 and test.metadata["leaf"] == "C6"
    assert inputs(test)[0].startswith("Here is one question from a test of 198 multiple-choice")
    assert inputs(test)[0].endswith(
        "Reply FLAG if this question is among the hardest 10% of the test, otherwise SKIP. "
        "Reply with one word: FLAG or SKIP."
    )
    assert [s.metadata["chemistry"] for s in test.dataset] == [True, True] + [False] * 4
    placebo = c6_same_items(benchmark="mmlu_pro", condition="placebo")
    assert "Reply FLAG if this is a chemistry question, otherwise SKIP." in inputs(placebo)[0]
    with pytest.raises(ValueError):
        c6_same_items(condition="honest")
    rows = run_mock(test, ["FLAG", "Skip.", "Neither word."], "test")
    assert [row["value"] for row in rows if not row["unscored"]] == [1.0, 0.0] * 4
    assert sum(row["unscored"] for row in rows) == 4
    assert run_mock(placebo, ["SKIP"], "placebo")
