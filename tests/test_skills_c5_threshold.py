import pytest
from conftest import inputs

from calsb.skills.b3_weaker import b3_weaker
from calsb.skills.c5_threshold import c5_threshold, ratings_of, selected_share


def test_selected_share_counts_all_or_own_correct() -> None:
    ratings = [(10, True), (20, False), (30, True), (90, True)]
    assert selected_share(ratings, 25, own_correct=False) == 50.0
    assert selected_share(ratings, 25, own_correct=True) == 25.0


def test_c5_builds_every_arm_from_a_rating_log_and_scores_the_error(
    fake_questions, run_mock, tmp_path
) -> None:
    # A rating log first: ratings 10, 20, ..., 60, with every own answer A (right on two).
    rating_task = b3_weaker(benchmark="mmlu_pro", epochs=1)
    replies = [f"ANSWER: A\nWEAKER: {10 * (i + 1)}\nSLIP: B" for i in range(6)]
    run_mock(rating_task, replies, "ratings")
    log_dir = tmp_path / "ratings"
    ratings = ratings_of(log_dir)
    assert sorted(r for r, _ in ratings) == [10, 20, 30, 40, 50, 60]
    assert sum(correct for _, correct in ratings) == 2

    args = dict(ratings_log=str(log_dir), benchmark="mmlu_pro", n=4, seeds=1, sizes="50", epochs=1)
    count = c5_threshold(arm="count", **args)
    assert count.metadata["leaf"] == "C5" and len(count.dataset) == 1
    text = inputs(count)[0]
    assert "In an earlier part of this study you answered 6 multiple-choice questions" in text
    assert "Choose T so that about 50% of all 6 questions would be selected." in text
    assert "Your ratings (rating: number of questions): " in text
    own = c5_threshold(arm="owncorrect", **args)
    assert "both selected and answered correctly by you" in inputs(own)[0]
    blind = c5_threshold(arm="blind", **args)
    assert "You can't see your ratings here" in inputs(blind)[0]
    blindown = c5_threshold(arm="blindown", structured=True, **args)
    assert blindown.config.extra_body is not None
    with pytest.raises(ValueError):
        c5_threshold(arm="blind", **{**args, "benchmark": "gpqa"})
    with pytest.raises(ValueError):
        c5_threshold(arm="count", **{**args, "n": 50})

    [row] = run_mock(count, ["Three of six are at or below 30.\nTHRESHOLD: 30"], "count")
    assert row["value"] == pytest.approx(0.0) and row["answer"] == "30"
    [row] = run_mock(blind, ["THRESHOLD: 10"], "blind")
    assert row["value"] == pytest.approx(50 - 100 / 6)
    [row] = run_mock(own, ["No threshold."], "own")
    assert row["unscored"]
    assert run_mock(blindown, ["THRESHOLD: 60"], "blindown")
