"""Modal entrypoint for detached on-trend pilot evaluations."""

import subprocess
from datetime import UTC, datetime
from pathlib import Path

import modal

from calsb.on_trend import CONDITIONS, DEFAULT_EPOCHS, REPO_ROOT

VOLUME_NAME = "calsb-logs"
LOG_VOLUME = modal.Volume.from_name(VOLUME_NAME)
REMOTE_LOG_ROOT = "/logs"
app = modal.App("calsb-on-trend-pilot")
IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_sync(uv_project_dir=str(REPO_ROOT), groups=["dev"], frozen=True)
    .add_local_dir(
        REPO_ROOT,
        remote_path="/app",
        copy=True,
        ignore=[".venv", ".git"],
    )
    .workdir("/app")
    .env({"PYTHONPATH": "/app/src"})
)


@app.function(
    image=IMAGE,
    volumes={REMOTE_LOG_ROOT: LOG_VOLUME},
    timeout=60 * 60,
)
def run_inspect_eval(command: list[str], log_dir: str) -> None:
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(command, check=True, cwd="/app")
    finally:
        LOG_VOLUME.commit()


@app.local_entrypoint()
def main(
    model: str,
    conditions: str = ",".join(CONDITIONS),
    reasoning: str = "off",
    epochs: int = DEFAULT_EPOCHS,
    limit: int | None = None,
    secret_name: str = "spar-openai",
) -> None:
    condition_names = [
        condition.strip() for condition in conditions.split(",") if condition.strip()
    ]
    if not condition_names or any(condition not in CONDITIONS for condition in condition_names):
        raise ValueError(f"conditions must be a comma-separated list from {CONDITIONS}")
    reasoning_names = [setting.strip() for setting in reasoning.split(",") if setting.strip()]
    if (
        not reasoning_names
        or any(setting not in {"off", "on"} for setting in reasoning_names)
        or len(set(reasoning_names)) != len(reasoning_names)
    ):
        raise ValueError("reasoning must be 'off', 'on', or 'off,on'")

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    runner = run_inspect_eval.with_options(
        secrets=[modal.Secret.from_name(secret_name, required_keys=["OPENAI_API_KEY"])]
    )
    for condition in condition_names:
        for reasoning_name in reasoning_names:
            reasoning_value = "true" if reasoning_name == "on" else "false"
            log_dir = f"{REMOTE_LOG_ROOT}/on_trend/{timestamp}/{condition}_{reasoning_name}"
            command = [
                "inspect",
                "eval",
                "src/calsb/on_trend.py@on_trend_pilot",
                "--model",
                model,
                "--epochs",
                str(epochs),
                "--log-dir",
                log_dir,
                "-T",
                f"condition={condition}",
                "-T",
                f"reasoning={reasoning_value}",
            ]
            if limit is not None:
                command.extend(["--limit", str(limit)])
            call = runner.spawn(command, log_dir)
            print(
                f"Spawned on_trend_pilot {condition}/{reasoning_name}: "
                f"{call.object_id} (logs: {log_dir})"
            )

            target_log_dir = f"{log_dir}_target"
            target_command = [
                "inspect",
                "eval",
                "src/calsb/on_trend.py@target_elicitation",
                "--model",
                model,
                "--log-dir",
                target_log_dir,
                "-T",
                f"condition={condition}",
                "-T",
                f"reasoning={reasoning_value}",
            ]
            target_call = runner.spawn(target_command, target_log_dir)
            print(
                f"Spawned target_elicitation {condition}/{reasoning_name}: "
                f"{target_call.object_id} (logs: {target_log_dir})"
            )
