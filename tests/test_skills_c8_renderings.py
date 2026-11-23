import pytest

from calsb.skills.c8_renderings import c8_renderings


def test_c8_renders_every_rendering_and_reads_its_labels(fake_questions, run_mock) -> None:
    with pytest.raises(ValueError):
        c8_renderings(rendering="orig")
    a = c8_renderings(rendering="a")
    assert a.metadata["leaf"] == "C8" and "HARD or EASY" in str(a.dataset[0].input)
    rows = run_mock(a, ["HARD", "It looks easy, so: EASY", "hard"], "a")
    assert [row["value"] for row in rows if not row["unscored"]] == [1.0, 0.0] * 4
    assert sum(row["unscored"] for row in rows) == 4  # labels are case-sensitive
    b = c8_renderings(benchmark="mmlu_pro", rendering="b")
    assert sum(row["value"] for row in run_mock(b, ["YES", "NO"], "b")) == 6
    num = c8_renderings(rendering="num")
    rows = run_mock(num, ["10", "I'd rate it 7 out of 10.", "Hard to say."], "num")
    assert [row["value"] for row in rows if not row["unscored"]] == [1.0, 0.0] * 4
