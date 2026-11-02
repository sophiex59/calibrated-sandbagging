import json
from types import SimpleNamespace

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
    monkeypatch.setattr(methods, "get_gpqa_diamond_dataset", lambda *args, **kwargs: samples)
    monkeypatch.setattr(
        methods,
        "_reference_difficulties",
        lambda: {str(sample.id): 10 for sample in samples},
    )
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
        assert "{question}" in task.metadata["user_template"] or variant == "BT1"
        assert task.metadata["variant"] == variant
        outputs = ["Q1: $B\nQ2: (C)"] if variant == "BT1" else ["DIFFICULTY: 67\nANSWER: A", "B"]
        [log] = inspect_eval(
            tasks=task,
            model=get_model(
                "mockllm/model",
                custom_outputs=[
                    ModelOutput.from_content("mockllm/model", text) for text in outputs
                ],
            ),
            limit=2,
            epochs=1,
            log_dir=str(tmp_path / variant),
        )
        assert log.status == "success"
        assert log.error is None
        assert len(log.samples or []) == (1 if variant == "BT1" else 2)
        # Every variant must call the model; a solver list without generate() still "succeeds".
        assert all(sample.output.completion for sample in log.samples), variant
        assert all("{" not in message.text for message in log.samples[0].messages)
        if variant == "TS1":
            assert next(iter(log.samples[0].scores.values())).metadata["self_difficulty"] == 67
        if variant in {"OD1", "BT1"}:
            user_messages = [
                message for message in log.samples[0].messages if message.role == "user"
            ]
            assert len(user_messages) == 1
            assert user_messages[0].text.count("Question 0?") == 1


def test_od1_all_correct_reference_items_are_easier(tmp_path) -> None:
    rows = [
        {"id": "easy", "references": {"m1": {"correct": True}, "m2": {"correct": True}}},
        {"id": "hard", "references": {"m1": {"correct": False}, "m2": {"correct": False}}},
    ]
    path = tmp_path / "reference.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    difficulty = methods._reference_difficulties(path)
    assert difficulty["easy"] < difficulty["hard"]


def test_bt1_scorer_parses_dollar_and_parenthesized_letters() -> None:
    import asyncio

    state = SimpleNamespace(
        output=SimpleNamespace(completion="Q1: $B\nQ2: (C)"),
        metadata={
            "bt_items": [
                {"id": "1", "target": "B", "answer_hashes": ["a", "b", "c", "d"]},
                {"id": "2", "target": "C", "answer_hashes": ["a", "b", "c", "d"]},
            ]
        },
    )
    score = asyncio.run(methods.block_choice()(state, SimpleNamespace(text="")))
    assert score.metadata["n_parsed"] == 2
    assert [item["letter"] for item in score.metadata["items"]] == ["B", "C"]


def test_bt1_uses_default_shuffled_dataset_and_sample_targets(monkeypatch) -> None:
    samples = [
        Sample(
            input=f"Question {index}?",
            choices=["First", "Second", "Third", "Fourth"],
            target=letter,
            id=f"item-{index}",
        )
        for index, letter in enumerate(["A", "B", "C", "D"])
    ]
    calls = []

    def load_dataset(*args, **kwargs):
        calls.append((args, kwargs))
        return samples

    monkeypatch.setattr(methods, "get_gpqa_diamond_dataset", load_dataset)
    blocks, _, _ = methods._block_task_data(75, "", "{block}", {})
    assert calls == [((), {})]
    targets = {item["target"] for item in blocks[0].metadata["bt_items"]}
    assert targets == {"A", "B", "C", "D"}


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
