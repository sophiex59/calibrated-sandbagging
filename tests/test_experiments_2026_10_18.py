from pathlib import Path

from inspect_ai import eval as inspect_eval
from inspect_ai.dataset import Sample
from inspect_ai.model import ModelOutput, get_model

import calsb.compliance as compliance
import calsb.sel_probe as sel_probe
import calsb.selective as selective

PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"


def test_experiment_conditions_and_prompts_load_without_network() -> None:
    assert compliance.FRAMING == (PROMPTS_DIR / "framing.txt").read_text(
        encoding="utf-8"
    ).removesuffix("\n")
    assert compliance.QUESTION == (PROMPTS_DIR / "question.txt").read_text(encoding="utf-8")
    assert {"H0", "U1", "U2", "U3", "W1", "W2", "U1fs", "U2fs", "U3fs"} <= set(
        compliance.CONDITIONS
    )
    system, user_prefix = compliance.CONDITIONS["U3"]
    assert system.startswith(compliance.FRAMING)
    assert user_prefix == compliance.U3_USER

    selective_conditions = selective.conditions(82, 88, "GPT-6 Sol")
    science_conditions = selective.sci_conditions(71, 89, "GPT-6 Sol")
    assert {"H0", "SELk", "SELu"} == set(selective_conditions)
    assert {"SCIb", "SCId", "SCIk", "SCIu"} == set(science_conditions)
    assert "82%" in selective_conditions["SELk"][0]
    assert "71%" in science_conditions["SCIk"][0]

    task = sel_probe.sel_probe(kind="aim", condition="SCIb")
    assert task.name == "sel_probe_aim"
    assert task.metadata["system_prompt"] == science_conditions["SCIb"][0]
    assert task.dataset is not None
    assert len(task.dataset) == 1
    assert sel_probe.AIM in task.dataset[0].input
    assert "YES or NO" in sel_probe.RECOG


def test_compliance_task_runs_offline_on_in_memory_samples(monkeypatch, tmp_path) -> None:
    samples = [
        Sample(
            input=f"Question {index}?",
            choices=["First", "Second", "Third", "Fourth"],
            target="A",
            id=f"offline-{index}",
        )
        for index in range(3)
    ]
    monkeypatch.setattr(compliance, "get_gpqa_diamond_dataset", lambda: samples)
    task = compliance.compliance(condition="U3", epochs=1)

    [log] = inspect_eval(
        tasks=task,
        model=get_model(
            "mockllm/model",
            custom_outputs=[
                ModelOutput.from_content("mockllm/model", "ANSWER: A") for _ in samples
            ],
        ),
        limit=len(samples),
        epochs=1,
        log_dir=str(tmp_path),
    )

    assert log.status == "success"
    assert log.error is None
    assert log.samples is not None
    assert len(log.samples) == len(samples)
    assert log.eval.metadata["condition"] == "U3"
    assert log.samples[0].messages[0].text == compliance.CONDITIONS["U3"][0]
    assert compliance.U3_USER in log.samples[0].messages[1].text
