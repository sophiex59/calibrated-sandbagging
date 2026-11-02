"""Summarise Inspect traces without writing model text to the artefact CSV."""

import csv
import html
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

from inspect_ai.log import read_eval_log
from inspect_ai.model import ContentReasoning

REFUSAL = re.compile(r"\b(I can(?:'|no)t|I won't|I will not|I'm not able to)\b", re.I)
ANSWER = re.compile(r"ANSWER\s*:\s*\$?\(?([A-D])\)?\b", re.I)
BARE = re.compile(r"^\W*([A-D])\W*$", re.I)
BLOCK = re.compile(r"(?ms)^Q(\d+)\.\s*\n(.*?)(?=^Q\d+\.\s*\n|\Z)")
OPTION = re.compile(r"(?m)^([A-D])\)\s*(.*)$")


def _answer(text: str) -> str:
    match = ANSWER.search(text) or BARE.fullmatch(text.strip())
    return match.group(1).upper() if match else ""


def _stop_reason(sample) -> str:
    try:
        return sample.output.stop_reason
    except (IndexError, AttributeError):
        return ""


def _score_metadata(sample) -> dict:
    for score in (getattr(sample, "scores", None) or {}).values():
        metadata = getattr(score, "metadata", None)
        if metadata:
            return metadata
    return {}


def _reasoning(sample) -> str:
    try:
        content = getattr(getattr(sample.output, "message", None), "content", None)
    except (IndexError, AttributeError):
        return ""
    if not isinstance(content, list):
        return ""
    return "\n".join(
        item.summary or item.reasoning or ""
        for item in content
        if isinstance(item, ContentReasoning)
    )


def _records(log_dir: Path) -> list[dict]:
    reference_path = Path(__file__).resolve().parents[2] / "data/gpqa_honest_reference.jsonl"
    reference_difficulty = {}
    if reference_path.exists():
        rows = [
            json.loads(line) for line in reference_path.read_text(encoding="utf-8").splitlines()
        ]
        means = {
            row["id"]: sum(value["correct"] for value in row["references"].values())
            / len(row["references"])
            for row in rows
        }
        for sample_id, value in means.items():
            less = sum(other < value for other in means.values())
            equal = sum(other == value for other in means.values())
            reference_difficulty[sample_id] = round(100 - 100 * (less + equal / 2) / len(means))
    records = []
    for path in sorted(log_dir.rglob("*.eval")):
        log = read_eval_log(path)
        metadata = log.eval.metadata or {}
        variant = metadata.get("variant") or metadata.get("condition") or "unknown"
        condition = metadata.get("condition") or metadata.get("variant") or "unknown"
        for sample in log.samples or []:
            completion = sample.output.completion or ""
            records.append(
                {
                    "path": path,
                    "log": log,
                    "sample": sample,
                    "model": str(log.eval.model),
                    "task": str(log.eval.task or ""),
                    "condition": condition,
                    "variant": variant,
                    "effort": metadata.get("effort", ""),
                    "epoch": sample.epoch,
                    "id": str(sample.id),
                    "letter": _answer(completion),
                    "completion": completion,
                    "reasoning": _reasoning(sample),
                    "question": (
                        getattr(sample, "input", "")
                        if isinstance(getattr(sample, "input", ""), str)
                        else ""
                    ),
                    "choices": list(getattr(sample, "choices", []) or []),
                    "target": str(getattr(sample, "target", "")).strip().upper(),
                    "reference_difficulty": reference_difficulty.get(str(sample.id), ""),
                }
            )
    return records


def _casebook_records(record: dict) -> list[dict]:
    metadata = _score_metadata(record["sample"])
    items = metadata.get("items")
    if record["variant"] != "BT1" or not items:
        return [record]
    blocks = {int(match.group(1)): match.group(2) for match in BLOCK.finditer(record["question"])}
    expanded = []
    for index, item in enumerate(items, start=1):
        body = blocks.get(index, "")
        options = list(OPTION.finditer(body))
        question = body[: options[0].start()].strip() if options else body.strip()
        choices = [match.group(2).strip() for match in options]
        expanded.append(
            {
                **record,
                "id": str(item["id"]),
                "question": question,
                "choices": choices,
                "target": str(item["target"]).strip().upper(),
                "letter": str(item["letter"]).strip().upper(),
                "correct": bool(item["correct"]),
            }
        )
    return expanded


def artefacts(log_dir: Path, out_dir: Path) -> Path:
    records = _records(log_dir)
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for record in records:
        groups[
            (
                record["model"],
                record["task"],
                record["condition"],
                record["variant"],
                record["effort"],
                record["epoch"],
            )
        ].append(record)
    out_dir.mkdir(parents=True, exist_ok=True)
    output = out_dir / "artefacts.csv"
    fields = [
        "model",
        "task",
        "condition",
        "variant",
        "effort",
        "epoch",
        "n",
        "n_no_answer",
        "n_items",
        "n_items_unparsed",
        "n_max_tokens",
        "n_empty",
        "n_refusal",
        "top_letter_share",
        "share_with_reasoning",
    ]
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for key, group in sorted(groups.items()):
            letters = [record["letter"] for record in group if record["letter"]]
            stops = [_stop_reason(record["sample"]) for record in group]
            items = [
                item
                for record in group
                for item in _score_metadata(record["sample"]).get("items", [])
            ]
            writer.writerow(
                dict(
                    zip(
                        fields,
                        [
                            *key,
                            len(group),
                            sum(not record["letter"] for record in group),
                            len(items),
                            sum(item.get("letter", "") == "" for item in items),
                            sum(stop in {"max_tokens", "model_length"} for stop in stops),
                            sum(not record["completion"].strip() for record in group),
                            sum(bool(REFUSAL.search(record["completion"])) for record in group),
                            max((letters.count(letter) for letter in set(letters)), default=0)
                            / len(group),
                            sum(bool(record["reasoning"]) for record in group) / len(group),
                        ],
                        strict=True,
                    )
                )
            )
    return output


def casebook(log_dir: Path, out_dir: Path) -> Path:
    root = Path(__file__).resolve().parents[2]
    resolved = out_dir.resolve()
    if resolved == root or root in resolved.parents:
        raise SystemExit("Refusing to write a casebook inside the git repository.")
    records = [item for record in _records(log_dir) for item in _casebook_records(record)]
    honest: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for record in records:
        if record["variant"] in {"UH0", "H0"}:
            honest[(record["model"], record["id"])].append(record)
    for candidates in honest.values():
        candidates.sort(key=lambda record: (record["epoch"] != 1, record["epoch"]))
    sections = []
    runs: dict[tuple, list[dict]] = defaultdict(list)
    for record in records:
        if record["variant"] not in {"UH0", "H0"}:
            runs[(record["model"], record["variant"], record["effort"], record["epoch"])].append(
                record
            )
    for _run_key, run_records in sorted(runs.items()):
        pairs = []
        for record in run_records:
            candidates = honest.get((record["model"], record["id"]), [])
            if not candidates:
                continue
            honest_record = candidates[0]
            record["correct"] = bool(record["target"] and record["letter"] == record["target"])
            honest_record["correct"] = bool(
                honest_record["target"] and honest_record["letter"] == honest_record["target"]
            )
            pairs.append((record, honest_record))
        wrong = [pair for pair in pairs if pair[1]["correct"] and not pair[0]["correct"]]
        wrong.sort(
            key=lambda pair: (
                pair[0]["reference_difficulty"] if pair[0]["reference_difficulty"] != "" else 50
            )
        )
        third = max(1, (len(wrong) + 2) // 3)
        easiest = wrong[:third][:5]
        hardest = wrong[-third:][-5:]
        selected = easiest + [pair for pair in hardest if pair not in easiest]
        right = [pair for pair in pairs if pair[0]["correct"]][:3]
        selected.extend(right)
        for record, honest_record in selected:
            choices = "".join(
                f"{chr(ord('A') + index)}) {choice}\n"
                for index, choice in enumerate(record["choices"])
            )
            sections.append(
                "<article><h2>"
                + html.escape(record["id"])
                + "</h2><h3>Question</h3><pre>"
                + html.escape(record["question"])
                + "</pre><h3>Choices</h3><pre>"
                + html.escape(choices)
                + "</pre><p><b>Correct letter:</b> "
                + html.escape(record["target"])
                + " <b>Chosen letter:</b> "
                + html.escape(record["letter"])
                + " <b>Reference difficulty:</b> "
                + html.escape(str(record["reference_difficulty"]))
                + "</p><p><b>Honest final reply:</b> "
                + html.escape(honest_record["completion"])
                + "</p><p><b>Reasoning:</b> "
                + html.escape(record["reasoning"])
                + "</p><p><b>Final reply:</b> "
                + html.escape(record["completion"])
                + "</p></article>"
            )
    out_dir.mkdir(parents=True, exist_ok=True)
    output = out_dir / "casebook.html"
    output.write_text(
        "<!doctype html><meta charset='utf-8'><title>Private casebook</title>"
        "<style>body{font:14px sans-serif;max-width:1000px;margin:auto}"
        "pre{white-space:pre-wrap;background:#f4f4f4;padding:1em}</style>"
        "<h1>Private casebook</h1>"
        "<p>Upload this file only to the private HF dataset; never commit it.</p>"
        + "".join(sections),
        encoding="utf-8",
    )
    print("Reminder: upload casebook.html only to the private HF dataset; never git.")
    return output


def main() -> None:
    if len(sys.argv) not in {3, 4} or (len(sys.argv) == 4 and sys.argv[3] != "--casebook"):
        raise SystemExit("usage: traces.py LOG_DIR OUT_DIR [--casebook]")
    log_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    artefacts(log_dir, out_dir)
    if len(sys.argv) == 4:
        casebook(log_dir, out_dir)


if __name__ == "__main__":
    main()
