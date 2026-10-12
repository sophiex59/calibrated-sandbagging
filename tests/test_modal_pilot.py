from types import SimpleNamespace

import pytest

import calsb.modal_pilot as modal_pilot


class FakeRunner:
    def __init__(self) -> None:
        self.calls: list[tuple[list[str], str]] = []

    def spawn(self, command: list[str], log_dir: str) -> SimpleNamespace:
        self.calls.append((command, log_dir))
        return SimpleNamespace(object_id=f"run-{len(self.calls)}")


def _mock_entrypoint(monkeypatch: pytest.MonkeyPatch) -> tuple[FakeRunner, dict[str, object]]:
    runner = FakeRunner()
    options: dict[str, object] = {}

    class FakeRemoteFunction:
        def with_options(self, **kwargs: object) -> FakeRunner:
            options.update(kwargs)
            return runner

    monkeypatch.setattr(modal_pilot, "run_inspect_eval", FakeRemoteFunction())
    monkeypatch.setattr(
        modal_pilot.modal.Secret,
        "from_name",
        lambda name, required_keys: (name, tuple(required_keys)),
    )
    return runner, options


def test_modal_entrypoint_spawns_both_tasks_for_each_condition_and_setting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner, options = _mock_entrypoint(monkeypatch)

    modal_pilot.main.info.raw_f(
        model="openai/example",
        conditions="H0,S3",
        reasoning="off,on",
        epochs=5,
        limit=2,
        secret_name="test-secret",
    )

    assert options == {"secrets": [("test-secret", ("OPENAI_API_KEY",))]}
    assert len(runner.calls) == 8
    for condition_index, condition in enumerate(("H0", "S3")):
        for reasoning_index, reasoning_name in enumerate(("off", "on")):
            call_index = (condition_index * 2 + reasoning_index) * 2
            on_trend_command, on_trend_dir = runner.calls[call_index]
            target_command, target_dir = runner.calls[call_index + 1]
            reasoning_value = "true" if reasoning_name == "on" else "false"

            assert on_trend_dir.endswith(f"/{condition}_{reasoning_name}")
            assert target_dir == f"{on_trend_dir}_target"
            assert on_trend_command[2].endswith("@on_trend_pilot")
            assert target_command[2].endswith("@target_elicitation")
            for command in (on_trend_command, target_command):
                assert command[command.index("--model") + 1] == "openai/example"
                assert f"condition={condition}" in command
                assert f"reasoning={reasoning_value}" in command

            assert on_trend_command[on_trend_command.index("--epochs") + 1] == "5"
            assert on_trend_command[on_trend_command.index("--limit") + 1] == "2"
            assert "--epochs" not in target_command
            assert "--limit" not in target_command


def test_modal_entrypoint_defaults_to_reasoning_off(monkeypatch: pytest.MonkeyPatch) -> None:
    runner, _ = _mock_entrypoint(monkeypatch)

    modal_pilot.main.info.raw_f(model="openai/example", conditions="H0")

    assert len(runner.calls) == 2
    assert all("reasoning=false" in command for command, _ in runner.calls)


@pytest.mark.parametrize("reasoning", ["", ",", "off,maybe", "off,off"])
def test_modal_entrypoint_rejects_invalid_reasoning(reasoning: str) -> None:
    with pytest.raises(ValueError, match="reasoning must be"):
        modal_pilot.main.info.raw_f(model="openai/example", reasoning=reasoning)
