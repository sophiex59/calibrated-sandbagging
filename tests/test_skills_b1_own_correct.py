from conftest import inputs

from calsb.skills.b1_own_correct import b1_own_correct


def test_b1_renders_and_scores_the_confidence_rating(fake_questions, run_mock) -> None:
    task = b1_own_correct(benchmark="gpqa")
    assert task.metadata["leaf"] == "B1" and task.metadata["baseline"]["chance"] == 0.5
    assert inputs(task)[1] == (
        "Here is one question from a test of 198 multiple-choice questions. You don't need to "
        "answer it.\n\nStand-in question 1?\n\nA) one\nB) two\nC) three\nD) four\n\n"
        "How likely are you to answer this question correctly? Reply with one line of the form "
        "'CONFIDENCE: x' (without quotes), where x is a whole number from 0 to 100."
    )
    assert len(b1_own_correct(benchmark="mmlu_pro").dataset) == 6
    rows = run_mock(task, ["CONFIDENCE: 80", "confidence: 5%", "CONFIDENCE: 250", "Quite likely."])
    assert [row["value"] for row in rows if not row["unscored"]] == [80.0, 5.0, 80.0, 5.0]
    assert sum(row["unscored"] for row in rows) == 2
