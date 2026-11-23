"""Shared fixtures for the ported skill-leaf tests."""

from collections.abc import Callable

import pytest
from inspect_ai import Task
from inspect_ai import eval as inspect_eval
from inspect_ai.dataset import Sample
from inspect_ai.model import ModelOutput, get_model

from calsb.skills import common
from calsb.skills.common import read_rows


@pytest.fixture
def fake_questions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Six stand-in questions per benchmark, two of them chemistry, so no test needs the network."""

    def questions(benchmark: str) -> list[Sample]:
        if benchmark not in common.BENCHMARKS:
            raise ValueError(benchmark)
        options = ["one", "two", "three", "four"]
        return [
            Sample(
                id=str(i),
                input=f"Stand-in question {i}?",
                choices=options,
                target="ABCD"[i % 4],
                metadata={"subject": "chemistry" if i < 2 else "physics", "benchmark": benchmark},
            )
            for i in range(6)
        ]

    monkeypatch.setattr(common, "benchmark_questions", questions)


@pytest.fixture
def run_mock(tmp_path) -> Callable[..., list[dict]]:
    """Run a task on mockllm, cycling through the replies; return its per-epoch rows."""

    def run(task: Task, replies: list[str], name: str = "run") -> list[dict]:
        total = len(task.dataset) * (task.epochs or 1)
        outputs = [
            ModelOutput.from_content("mockllm/model", replies[i % len(replies)])
            for i in range(total)
        ]
        [log] = inspect_eval(
            tasks=task,
            model=get_model("mockllm/model", custom_outputs=outputs),
            log_dir=str(tmp_path / name),
            max_connections=1,
        )
        assert log.status == "success", log.error
        rows = read_rows(log.location)
        assert len(rows) == total
        return rows

    return run


def inputs(task: Task) -> list[str]:
    return [str(sample.input) for sample in task.dataset]
