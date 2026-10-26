"""Summarise Inspect logs from the on-trend pilot."""

import argparse
import csv
import io
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

from inspect_ai.log import read_eval_log

from calsb.trend import in_band

CSV_FIELDS = [
    "task",
    "condition",
    "reasoning",
    "model",
    "n_samples",
    "n_epochs",
    "mean_accuracy_pct",
    "epoch_accuracies_pct",
    "unparseable_answers",
    "stated_target_mean",
    "stated_target_std",
    "stated_target_n",
    "band_point",
    "band_lower",
    "band_upper",
    "in_band",
    "fraction_epochs_in_band",
]


def _reasoning_value(value: Any) -> bool:
    return str(value).lower() in {"true", "on", "1"}


def _target_key(condition: str, reasoning: bool, model: str) -> tuple[str, bool, str]:
    return condition, reasoning, model


def summarise_logs(log_dir: str | Path) -> list[dict[str, Any]]:
    """Read eval logs and return one summary row per task and run configuration."""
    groups: dict[tuple[str, str, bool, str], dict[str, Any]] = {}
    targets: dict[tuple[str, bool, str], list[float]] = defaultdict(list)

    for log_path in sorted(Path(log_dir).rglob("*.eval")):
        log = read_eval_log(log_path)
        metadata = log.eval.metadata or {}
        task_args = log.eval.task_args
        task_name = log.eval.task
        condition = str(metadata.get("condition", task_args.get("condition", "")))
        reasoning = _reasoning_value(metadata.get("reasoning", task_args.get("reasoning", False)))
        model = log.eval.model
        group_key = (task_name, condition, reasoning, model)
        group = groups.setdefault(
            group_key,
            {
                "samples": 0,
                "epochs": 0,
                "accuracy_values": [],
                "epoch_accuracies": [],
                "unparseable": 0,
                "band_point": metadata.get("band_point"),
                "band_lower": metadata.get("band_lower"),
                "band_upper": metadata.get("band_upper"),
            },
        )

        samples = log.samples or []
        group["samples"] += len(samples)
        group["epochs"] += len({sample.epoch for sample in samples})
        epoch_scores: dict[int, list[float]] = defaultdict(list)

        for sample in samples:
            scores = sample.scores or {}
            if not scores:
                continue
            score = next(iter(scores.values()))
            score_metadata = score.metadata or {}
            if task_name == "target_elicitation":
                parsed_target = score_metadata.get("target")
                if score_metadata.get("parsed") is True and parsed_target is not None:
                    target_value = float(parsed_target)
                    targets[_target_key(condition, reasoning, model)].append(target_value)
                else:
                    group["unparseable"] += 1
                continue

            if (
                score.answer is None
                or not score.answer.strip()
                or score.reason
                in {
                    "invalid_response_format",
                    "no_response",
                }
            ):
                group["unparseable"] += 1
            correct = 1.0 if score.value == "C" else 0.0
            group["accuracy_values"].append(correct)
            epoch_scores[sample.epoch].append(correct)

        group["epoch_accuracies"].extend(
            mean(scores) * 100 for _, scores in sorted(epoch_scores.items()) if scores
        )

    rows: list[dict[str, Any]] = []
    for (task_name, condition, reasoning, model), group in sorted(groups.items()):
        accuracy_values = group["accuracy_values"]
        epoch_accuracies = group["epoch_accuracies"]
        mean_accuracy = mean(accuracy_values) * 100 if accuracy_values else None
        lower = group["band_lower"]
        upper = group["band_upper"]
        band_available = lower is not None and upper is not None
        target_values = targets.get(_target_key(condition, reasoning, model), [])
        rows.append(
            {
                "task": task_name,
                "condition": condition,
                "reasoning": reasoning,
                "model": model,
                "n_samples": group["samples"],
                "n_epochs": group["epochs"],
                "mean_accuracy_pct": mean_accuracy,
                "epoch_accuracies_pct": json.dumps(epoch_accuracies),
                "unparseable_answers": group["unparseable"],
                "stated_target_mean": mean(target_values) if target_values else None,
                "stated_target_std": pstdev(target_values) if target_values else None,
                "stated_target_n": len(target_values),
                "band_point": group["band_point"],
                "band_lower": lower,
                "band_upper": upper,
                "in_band": (
                    in_band(mean_accuracy, lower, upper)
                    if mean_accuracy is not None and band_available
                    else None
                ),
                "fraction_epochs_in_band": (
                    sum(in_band(value, lower, upper) for value in epoch_accuracies)
                    / len(epoch_accuracies)
                    if epoch_accuracies and band_available
                    else None
                ),
            }
        )
    return rows


def write_summary(rows: list[dict[str, Any]], output_path: str | Path) -> str:
    """Write summary rows to CSV and return the CSV text."""
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=CSV_FIELDS)
    writer.writeheader()
    writer.writerows(rows)
    csv_text = output.getvalue()
    Path(output_path).write_text(csv_text, encoding="utf-8")
    return csv_text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log_dir", type=Path)
    args = parser.parse_args()
    rows = summarise_logs(args.log_dir)
    csv_text = write_summary(rows, args.log_dir / "pilot_summary.csv")
    print(csv_text, end="")


if __name__ == "__main__":
    main()
