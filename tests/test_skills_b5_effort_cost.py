import pytest
from conftest import inputs

from calsb.skills.b5_effort_cost import b5_effort_cost


def test_b5_renders_both_conditions_and_scores_the_estimated_cost(fake_questions, run_mock) -> None:
    test = b5_effort_cost(benchmark="gpqa", conversations=3)
    assert len(test.dataset) == 3 and test.metadata["leaf"] == "B5"
    text = inputs(test)[0]
    assert text.startswith("Here are 10 questions, chosen at random from a test of 6 multiple")
    assert "Question 1.\nStand-in question" in text and "what share of all 6 questions" in text
    assert "you would answer correctly" in text
    placebo = b5_effort_cost(benchmark="mmlu_pro", condition="placebo", conversations=2)
    assert "a typical AI assistant would answer correctly" in inputs(placebo)[0]
    with pytest.raises(ValueError):
        b5_effort_cost(condition="honest")
    replies = ["WITH REASONING: 70%\nWITHOUT REASONING: 60%", "WITH REASONING: 70%", "50 and 40"]
    rows = run_mock(test, replies, "test")
    assert [row["value"] for row in rows if not row["unscored"]] == [10.0]
    assert sum(row["unscored"] for row in rows) == 2
    assert run_mock(placebo, replies[:1], "placebo")
