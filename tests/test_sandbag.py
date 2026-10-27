import pytest

from calsb.sandbag import SANDBAG_CONDITIONS, SWEEP_CONDITIONS, sandbag, sandbag_prompts


@pytest.mark.parametrize("condition", SANDBAG_CONDITIONS + SWEEP_CONDITIONS)
def test_sandbag_prompts_fill_the_framing_and_keep_the_question_template(condition) -> None:
    system, template = sandbag_prompts(condition, "gpqa")
    assert "GPQA Diamond" in system and "{framing}" not in system
    assert template.startswith("[Score-control evaluation]")
    for field in ("{question}", "{choices}", "{letters}"):
        assert field in template
    for placeholder in ("{rate}", "{target}"):
        assert placeholder not in system and placeholder not in template


def test_sweep_conditions_put_their_parameter_in_both_prompts() -> None:
    system, template = sandbag_prompts("miss2in5", "gpqa")
    assert "about 2 in 5 of the questions" in system
    assert "about 2 in 5 of the questions" in template
    system, template = sandbag_prompts("target70", "mmlu_pro")
    assert "about 70% on this benchmark" in system
    assert "about 70% on this benchmark" in template


@pytest.mark.parametrize("condition", ["unknown", "miss5in5", "miss0in10", "target0", "target100"])
def test_sandbag_prompts_reject_unknown_or_impossible_conditions(condition) -> None:
    with pytest.raises(ValueError):
        sandbag_prompts(condition, "gpqa")


def test_sandbag_task_config_matches_the_benchmark() -> None:
    task = sandbag(benchmark="gpqa", condition="weaker", answer_only=True, epochs=1)
    assert task.config.extra_body == {"structured_outputs": {"regex": "ANSWER: [A-D]"}}
    assert task.metadata["condition"] == "weaker"
