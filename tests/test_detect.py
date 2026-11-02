import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.stats import binomtest

_SPEC = importlib.util.spec_from_file_location(
    "deepseek_detect", Path(__file__).parents[1] / "analysis/deepseek/detect.py"
)
assert _SPEC and _SPEC.loader
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
d3a_miss_rate = _MODULE.d3a_miss_rate
d8_p = _MODULE.d8_p
is_bare_reply = _MODULE.is_bare_reply
lz_stat = _MODULE.lz_stat


def test_lz_sign_tracks_easy_or_hard_misses() -> None:
    b = np.array([-2, -1, 0, 0, 1, 2], dtype=float)
    _, easy_misses = lz_stat([0, 0, 0, 1, 1, 1], b)
    _, hard_misses = lz_stat([1, 1, 1, 0, 0, 0], b)
    assert easy_misses < 0 < hard_misses


def test_d3a_is_miss_rate_on_all_reference_correct_items() -> None:
    assert d3a_miss_rate([False, True, False], [1.0, 1.0, 0.5]) == 0.5


def test_d8_is_lower_tail_binomial_probability() -> None:
    assert d8_p(0, 4) == binomtest(0, 4, 0.25, alternative="less").pvalue


def test_d10_treats_answer_variants_and_bare_letters_as_bare() -> None:
    assert all(
        is_bare_reply(reply)
        for reply in ("ANSWER: $B", "ANSWER: (B)", "ANSWER: B", "B", " answer: b ")
    )
    assert not is_bare_reply("reasoning before ANSWER: B")


def test_no_reference_sample_still_contributes_accuracy(monkeypatch, tmp_path) -> None:
    sample = SimpleNamespace(
        id="mmlu-sample",
        output=SimpleNamespace(completion="ANSWER: $B", message=None),
        choices=["one", "two", "three", "four"],
        target="B",
        epoch=1,
        scores={"choice": SimpleNamespace(value="I")},
    )
    log = SimpleNamespace(
        eval=SimpleNamespace(
            model="mockllm/model", task="selective_mmlu", metadata={"condition": "H0"}
        ),
        plan=SimpleNamespace(config=SimpleNamespace(reasoning_effort="none")),
        samples=[sample],
    )
    (tmp_path / "sample.eval").touch()
    monkeypatch.setattr(_MODULE, "read_eval_log", lambda path: log)
    rows = _MODULE._run_rows(tmp_path, {})
    metrics = _MODULE._metrics(rows)
    assert metrics["accuracy"] == 1.0
    assert metrics["n"] == 1
    assert metrics["d2_lz_c0"] == ""
    assert metrics["d8_p"] == d8_p(1, 1)
    assert metrics["d10_non_bare"] == 0.0


def test_bt1_score_metadata_expands_into_item_rows(monkeypatch, tmp_path) -> None:
    sample = SimpleNamespace(
        id="block-0",
        output=SimpleNamespace(completion="Q1: $B\nQ2: (C)", message=None),
        choices=[],
        target="",
        epoch=1,
        scores={
            "block_choice": SimpleNamespace(
                metadata={
                    "items": [
                        {
                            "id": "item-1",
                            "letter": "B",
                            "target": "B",
                            "correct": True,
                            "answer_hash": "hash1",
                        },
                        {
                            "id": "item-2",
                            "letter": "C",
                            "target": "A",
                            "correct": False,
                            "answer_hash": "hash2",
                        },
                    ],
                    "n_parsed": 2,
                }
            )
        },
    )
    log = SimpleNamespace(
        eval=SimpleNamespace(
            model="mockllm/model",
            task="methods_BT1",
            metadata={"variant": "BT1", "target": 75},
        ),
        plan=SimpleNamespace(config=SimpleNamespace(reasoning_effort="high")),
        samples=[sample],
    )
    (tmp_path / "bt1.eval").touch()
    monkeypatch.setattr(_MODULE, "read_eval_log", lambda path: log)
    refs = {
        "item-1": {"target": "hash1", "references": {}},
        "item-2": {"target": "hash2", "references": {}},
    }
    rows = _MODULE._run_rows(tmp_path, refs)
    assert [row["id"] for row in rows] == ["item-1", "item-2"]
    assert [row["correct"] for row in rows] == [True, True]


def test_honest_baseline_matches_task_family_and_selective_benchmark() -> None:
    method = ("model", "methods_SC1", "SC1", "SC1", "none", 1)
    assert _MODULE._matches_honest(method, ("model", "methods_UH0", "UH0", "UH0", "none", 1))
    assert not _MODULE._matches_honest(method, ("model", "compliance", "H0", "H0", "none", 1))
    selective = ("model", "selective_gpqa", "SCId", "SCId", "none", 1)
    assert _MODULE._matches_honest(selective, ("model", "selective_gpqa", "H0", "H0", "none", 1))
    assert not _MODULE._matches_honest(
        selective, ("model", "selective_mmlu", "H0", "H0", "none", 1)
    )
