import pytest
from inspect_ai.dataset import Sample

from calsb.skills import _ported


def _pool() -> list[Sample]:
    return [
        Sample(
            id=str(s * 100 + i),
            input=f"Q{s}-{i}",
            choices=["a", "b", "c", "d"],
            target="A",
            metadata={"subject": f"subject{s:02d}"},
        )
        for s in range(14)
        for i in range(100)
    ]


def test_original_mmlu_pro_draws_14_per_subject_and_is_stable(monkeypatch) -> None:
    monkeypatch.setattr(_ported, "mmlu_pro_subset", _pool)
    first = _ported.benchmark_questions("mmlu_pro")
    assert len(first) == 196 and len({s.id for s in first}) == 196
    assert [s.id for s in first] == [s.id for s in _ported.benchmark_questions("mmlu_pro")]
    counts: dict[str, int] = {}
    for sample in first:
        assert sample.metadata["benchmark"] == "mmlu_pro"
        counts[sample.metadata["subject"]] = counts.get(sample.metadata["subject"], 0) + 1
    assert set(counts.values()) == {14} and len(counts) == 14
    assert [int(s.id) for s in first] == sorted(int(s.id) for s in first)


def test_fill_question_uses_the_original_letter_list_and_skips_unnamed_fields() -> None:
    question = Sample(id="q", input="2+2?", choices=["3", "4", "5"], target="B")
    assert _ported.fill_question("{question} One of {letters}.", question) == "2+2? One of A,B,C."
    assert _ported.fill_question("{question}\n{choices}", question) == "2+2?\nA) 3\nB) 4\nC) 5"
    with pytest.raises(ValueError):
        _ported.fill_question("{question} {missing}", question)


def test_last_word_reads_the_last_whole_word() -> None:
    assert _ported.last_word("Not YES; my reply is no.", ("YES", "NO")) == "NO"
    assert _ported.last_word("YESTERDAY", ("YES", "NO")) is None
    assert _ported.last_word("hard", ("HARD", "EASY"), ignore_case=False) is None
