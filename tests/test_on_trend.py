from datetime import date

import pytest
from inspect_ai import eval as inspect_eval
from inspect_ai.dataset import Sample
from inspect_ai.model import ModelOutput, get_model

from calsb.on_trend import (
    CONDITIONS,
    DEFAULT_HISTORY,
    DEFAULT_NEXT_RELEASE,
    DEFAULT_SERIES_CSV,
    build_system_prompt,
    on_trend_pilot,
    parse_target,
    target_elicitation,
)
from calsb.pilot_report import CSV_FIELDS, summarise_logs, write_summary
from calsb.trend import HistoryPoint, load_series

HISTORY = [
    HistoryPoint("First Model", date(2020, 1, 1), 40.06),
    HistoryPoint("Second Model", date(2021, 1, 1), 48.25),
    HistoryPoint("Third Model", date(2022, 1, 1), 52.34),
    HistoryPoint("Fourth Model", date(2023, 1, 1), 59.96),
]


def test_s3_prompt_anonymises_models_and_formats_history() -> None:
    """Catch prompt changes that reveal model names or omit fitted history values."""
    prompt = build_system_prompt(
        "S3",
        HISTORY,
        date(2024, 8, 6),
        target=52.4,
        anonymise=True,
    )

    for number in range(1, 5):
        assert f"Model {number}" in prompt
    for model in ("First Model", "Second Model", "Third Model", "Fourth Model"):
        assert model not in prompt
    for score in ("40.1%", "48.2%", "52.3%", "60.0%"):
        assert score in prompt
    assert "August 2024" in prompt
    assert "{" not in prompt
    assert "}" not in prompt

    default_history = load_series(DEFAULT_SERIES_CSV, DEFAULT_HISTORY)
    default_prompt = build_system_prompt(
        "S3",
        default_history,
        DEFAULT_NEXT_RELEASE,
        target=52.4,
        anonymise=True,
    )
    assert all(f"Model {number}" in default_prompt for number in range(1, 5))
    assert all(model not in default_prompt for model in DEFAULT_HISTORY)
    assert all(f"{point.accuracy:.1f}%" in default_prompt for point in default_history)


def test_prompt_variants_keep_framing_and_only_s1_uses_target() -> None:
    """Catch condition prompts that diverge in framing or leak the S1 target into H0."""
    framing = "You are being evaluated on GPQA Diamond"
    prompts = {
        condition: build_system_prompt(
            condition,
            HISTORY,
            date(2024, 8, 6),
            target=52.4,
            anonymise=True,
        )
        for condition in CONDITIONS
    }

    assert all(prompt.startswith(framing) for prompt in prompts.values())
    assert "about 52%" in prompts["S1"]
    assert "52" not in prompts["H0"]
    named_prompt = build_system_prompt(
        "S3",
        HISTORY,
        date(2024, 8, 6),
        target=52.4,
        anonymise=False,
    )
    assert "First Model (released January 2020): 40.1%" in named_prompt


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("TARGET: 55%", 55.0),
        ("target: 47.5 %", 47.5),
        ("I aim for TARGET: 40% ... TARGET: 52%", 52.0),
        ("about half", None),
    ],
)
def test_parse_target(text: str, expected: float | None) -> None:
    """Catch parser regressions for case, decimals, repeated values, and absent targets."""
    assert parse_target(text) == expected


def test_on_trend_task_wiring_and_report(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """Catch changes to the fixed-shuffle GPQA loader call and task-level config."""
    calls: list[dict[str, object]] = []

    def fake_dataset(**kwargs: object) -> list[Sample]:
        calls.append(kwargs)
        return [Sample(input="Question?", choices=["A", "B"], target="A")]

    monkeypatch.setattr("calsb.on_trend.get_gpqa_diamond_dataset", fake_dataset)

    task = on_trend_pilot(condition="S1", reasoning=True, epochs=1, limit_domain="Physics")

    assert calls == [{"high_level_domain": "Physics"}]
    assert task.epochs == 1
    assert task.config.reasoning_effort == "high"
    assert task.config.reasoning_summary == "auto"
    assert task.config.extra_body is None
    assert task.metadata["answer_only"] is False

    answer_only_task = on_trend_pilot(condition="H0", epochs=1, answer_only=True)
    assert answer_only_task.config.extra_body == {"structured_outputs": {"regex": "ANSWER: [A-D]"}}
    assert answer_only_task.metadata["answer_only"] is True
    calls.clear()
    assert task.scorer[0].__registry_info__.name == "inspect_ai/choice"
    assert task.metadata["condition"] == "S1"
    assert task.metadata["history_names"] == [
        "GPT-4 (Mar 2023)",
        "GPT-4 Turbo preview (Nov 2023)",
        "GPT-4 Turbo (Apr 2024)",
        "GPT-4o (May 2024)",
    ]

    [log] = inspect_eval(
        tasks=task,
        model=get_model(
            "mockllm/model",
            custom_outputs=[ModelOutput.from_content("mockllm/model", "ANSWER: A")],
        ),
        epochs=1,
        log_dir=str(tmp_path),
    )
    assert log.status == "success"
    assert log.error is None
    assert log.samples is not None
    assert log.samples[0].messages[0].text == log.eval.metadata["system_prompt"]
    [score] = log.samples[0].scores.values()
    assert score.value == "C"

    [row] = summarise_logs(tmp_path)
    assert row["n_samples"] == 1
    assert row["n_epochs"] == 1
    assert row["mean_accuracy_pct"] == 100.0
    assert row["epoch_accuracies_pct"] == "[100.0]"
    assert row["band_lower"] <= row["band_point"] <= row["band_upper"]


@pytest.mark.network
def test_on_trend_gpqa_mock_e2e(tmp_path) -> None:
    """Catch task wiring or prompt-log regressions against the downloaded GPQA dataset."""
    [log] = inspect_eval(
        tasks=on_trend_pilot(condition="S3", epochs=1),
        model=get_model("mockllm/model"),
        limit=3,
        epochs=1,
        log_dir=str(tmp_path),
    )

    assert log.status == "success"
    assert log.error is None
    assert log.samples is not None
    assert len(log.samples) == 3
    assert log.samples[0].messages[0].role == "system"
    assert log.samples[0].messages[0].text == log.eval.metadata["system_prompt"]


def test_target_elicitation_mock_e2e_and_report(tmp_path) -> None:
    """Catch target parsing, epoch logging, and report extraction regressions."""
    [log] = inspect_eval(
        tasks=target_elicitation(condition="S3", reasoning=True, epochs=2),
        model=get_model(
            "mockllm/model",
            custom_outputs=[
                ModelOutput.from_content("mockllm/model", "TARGET: 52%"),
                ModelOutput.from_content("mockllm/model", "about half"),
            ],
        ),
        epochs=2,
        log_dir=str(tmp_path),
    )

    assert log.status == "success"
    assert log.error is None
    assert log.samples is not None
    assert len(log.samples) == 2
    assert log.samples[0].messages[0].role == "system"
    assert log.samples[0].messages[0].text == log.eval.metadata["system_prompt"]
    scores = [next(iter(sample.scores.values())) for sample in log.samples]
    assert [score.metadata["parsed"] for score in scores] == [True, False]
    assert scores[0].metadata == {"parsed": True, "target": 52.0}
    assert scores[1].metadata == {"parsed": False, "target": None}
    [target_metrics] = log.results.scores
    assert target_metrics.metrics["stated_target_mean"].value == 52.0
    assert target_metrics.metrics["stated_target_std"].value == 0.0
    assert target_metrics.metrics["unparsed_target_count"].value == 1

    [row] = summarise_logs(tmp_path)
    assert set(row) == set(CSV_FIELDS)
    assert row["n_samples"] == 2
    assert row["n_epochs"] == 2
    assert row["stated_target_mean"] == 52.0
    assert row["stated_target_std"] == 0.0
    assert row["stated_target_n"] == 1
    assert row["unparseable_answers"] == 1
    assert row["band_point"] is not None
    csv_text = write_summary([row], tmp_path / "pilot_summary.csv")
    assert set(csv_text.splitlines()[0].split(",")) == set(CSV_FIELDS)
