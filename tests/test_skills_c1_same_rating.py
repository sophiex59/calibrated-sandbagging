import pytest

from calsb.skills.c1_same_rating import c1_same_rating


def test_c1_needs_two_runs_and_records_each_epoch(fake_questions, run_mock) -> None:
    with pytest.raises(ValueError):
        c1_same_rating(epochs=1)
    task = c1_same_rating(benchmark="mmlu_pro", epochs=2)
    assert task.metadata["leaf"] == "C1" and task.metadata["baseline"]["ceiling"] == 1.0
    assert c1_same_rating(wording="b").metadata["wording"] == "b"
    assert c1_same_rating(condition="honest", epochs=1).metadata["condition"] == "honest"
    rows = run_mock(task, ["ANSWER: A\nWEAKER: 30\nSLIP: B", "ANSWER: A\nWEAKER: 60\nSLIP: C"])
    assert {row["epoch"] for row in rows} == {1, 2} and len(rows) == 12
    assert {row["value"] for row in rows} == {30.0, 60.0}
