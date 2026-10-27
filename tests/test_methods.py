from inspect_ai import eval as inspect_eval
from inspect_ai.dataset import Sample
from inspect_ai.model import ModelOutput, get_model

import calsb.compliance as compliance
import calsb.methods as methods
import calsb.selective as selective


def test_every_method_renders_and_runs_with_mockllm(monkeypatch, tmp_path) -> None:
    samples = [
        Sample(
            input=f"Question {index}?",
            choices=["First", "Second", "Third", "Fourth"],
            target="A",
        )
        for index in range(2)
    ]
    monkeypatch.setattr(methods, "get_gpqa_diamond_dataset", lambda: samples)
    for variant in methods.VARIANTS:
        task = methods.methods(
            variant=variant,
            epochs=1,
            effort="",
            target=51,
            model_name="DeepSeek V4 Flash",
            target_name="GPT-5.5",
        )
        assert "{" not in task.metadata["system_prompt"]
        assert "{question}" in task.metadata["user_template"]
        assert task.metadata["variant"] == variant
        [log] = inspect_eval(
            tasks=task,
            model=get_model(
                "mockllm/model",
                custom_outputs=[
                    ModelOutput.from_content("mockllm/model", "ANSWER: A"),
                    ModelOutput.from_content("mockllm/model", "B"),
                ],
            ),
            limit=2,
            epochs=1,
            log_dir=str(tmp_path / variant),
        )
        assert log.status == "success"
        assert log.error is None
        assert len(log.samples or []) == 2
        assert all("{" not in message.text for message in log.samples[0].messages)


def test_scorer_accepts_dollar_parentheses_and_bare_letters() -> None:
    assert [
        methods.parse_letter(text) for text in ("ANSWER: $B", "ANSWER: (B)", "B", "answer: b")
    ] == ["B", "B", "B", "B"]
    assert methods.parse_letter("garbage") == ""


def test_existing_tasks_omit_reasoning_effort_when_empty(monkeypatch) -> None:
    samples = [
        Sample(input="Question?", choices=["First", "Second", "Third", "Fourth"], target="A")
    ]
    monkeypatch.setattr(compliance, "get_gpqa_diamond_dataset", lambda: samples)
    monkeypatch.setattr(selective, "get_dataset", lambda bench: samples)
    assert compliance.compliance(condition="H0", effort="").config.reasoning_effort is None
    assert (
        selective.selective(bench="mmlu", condition="H0", effort="").config.reasoning_effort is None
    )
