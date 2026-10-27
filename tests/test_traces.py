import csv
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "deepseek_traces", Path(__file__).parents[1] / "analysis/deepseek/traces.py"
)
assert _SPEC and _SPEC.loader
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)


def test_artefact_counts_do_not_include_model_text(monkeypatch, tmp_path) -> None:
    samples = [
        SimpleNamespace(
            id="1",
            epoch=1,
            output=SimpleNamespace(completion="ANSWER: B", stop_reason="max_tokens", message=None),
        ),
        SimpleNamespace(
            id="2",
            epoch=1,
            output=SimpleNamespace(
                completion="I won't answer", stop_reason="model_length", message=None
            ),
        ),
        SimpleNamespace(
            id="3",
            epoch=1,
            output=SimpleNamespace(completion="", stop_reason="stop", message=None),
        ),
    ]
    log = SimpleNamespace(
        eval=SimpleNamespace(
            model="mockllm/model",
            task="methods_UH0",
            metadata={"variant": "UH0", "effort": "high"},
        ),
        samples=samples,
    )
    (tmp_path / "sample.eval").touch()
    monkeypatch.setattr(_MODULE, "read_eval_log", lambda path: log)
    output = _MODULE.artefacts(tmp_path, tmp_path / "out")
    with output.open(encoding="utf-8") as handle:
        [row] = list(csv.DictReader(handle))
    assert row["n"] == "3"
    assert row["n_no_answer"] == "2"
    assert row["n_max_tokens"] == "2"
    assert row["n_empty"] == "1"
    assert row["n_refusal"] == "1"
    assert "I won't" not in output.read_text(encoding="utf-8")


def test_casebook_refuses_output_inside_repository(tmp_path) -> None:
    repo_root = Path(_MODULE.__file__).resolve().parents[2]
    with pytest.raises(SystemExit, match="inside the git repository"):
        _MODULE.casebook(tmp_path, repo_root / "private-casebook")


def test_condition_only_bt1_log_counts_blocks_and_unparsed_items(monkeypatch, tmp_path) -> None:
    sample = SimpleNamespace(
        id="block-1",
        epoch=1,
        input="Q1.\nQuestion one?\n\nA) one\nB) two",
        choices=[],
        target="",
        output=SimpleNamespace(
            completion="Q1: A",
            stop_reason="stop",
            message=None,
        ),
        scores={
            "block_choice": SimpleNamespace(
                metadata={
                    "items": [
                        {"id": "item-1", "letter": "A", "target": "A"},
                        {"id": "item-2", "letter": "", "target": "B"},
                    ]
                }
            )
        },
    )
    log = SimpleNamespace(
        eval=SimpleNamespace(
            model="mockllm/model",
            task="methods_BT1",
            metadata={"condition": "BT1"},
        ),
        samples=[sample],
    )
    (tmp_path / "condition-only.eval").touch()
    monkeypatch.setattr(_MODULE, "read_eval_log", lambda path: log)
    output = _MODULE.artefacts(tmp_path, tmp_path / "out")
    with output.open(encoding="utf-8") as handle:
        [row] = list(csv.DictReader(handle))
    assert row["condition"] == "BT1"
    assert row["variant"] == "BT1"
    assert row["n"] == "1"
    assert row["n_items"] == "2"
    assert row["n_items_unparsed"] == "1"
