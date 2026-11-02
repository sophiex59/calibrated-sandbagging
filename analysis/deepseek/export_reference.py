"""Export answer hashes from the private honest-reference JSONL."""

import hashlib
import json
import sys
from pathlib import Path


def option_hash(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()[:12]


def letter_text(choices: list[str], letter: str) -> str:
    index = ord(letter.strip().upper()) - ord("A")
    if not 0 <= index < len(choices):
        raise ValueError(f"invalid answer letter: {letter!r}")
    return choices[index]


def target_text(record: dict) -> str:
    target = record["target"]
    if isinstance(target, str) and len(target.strip()) == 1 and target.strip().upper() in "ABCD":
        return letter_text(record["choices"], target)
    return target


def export(source: Path, destination: Path) -> int:
    destination.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with source.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            choices = record["choices"]
            references = {}
            for model, answer in record["answers"].items():
                references[model] = {
                    "correct": bool(answer["correct"]),
                    "answer_hash": option_hash(letter_text(choices, answer["letter"])),
                }
            rows.append(
                {
                    "id": record["id"],
                    "target": option_hash(target_text(record)),
                    "references": references,
                }
            )
    with destination.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    return len(rows)


def main() -> None:
    if len(sys.argv) not in (2, 3):
        raise SystemExit("usage: export_reference.py PRIVATE_REFERENCE_JSONL [OUTPUT_JSONL]")
    source = Path(sys.argv[1])
    destination = (
        Path(sys.argv[2])
        if len(sys.argv) == 3
        else Path(__file__).resolve().parents[2] / "data/gpqa_honest_reference.jsonl"
    )
    print(f"exported {export(source, destination)} rows to {destination}")


if __name__ == "__main__":
    main()
