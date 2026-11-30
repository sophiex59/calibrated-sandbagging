"""E13's item bank and its deterministic renderings.

Worked example: MMLU-Pro chemistry item 9012 appears four ways here. `eval_mc` is exactly what the project's honest
runs send (the "You are being evaluated on MMLU-Pro ..." system prompt, then the question with lettered options and the
`ANSWER: $LETTER` instruction). `bare_mc` is the question and options with nothing else. `free` is the question alone,
only if its stem doesn't point at the options ("Which of the following ..."). `sft` is `bare_mc` followed by an
assistant turn that gives the correct letter, as a fine-tuning example would. The disguised and agentic renderings come
from `calsb.e13.tasks@rewrite`.

Items: the 1,400-question MMLU-Pro subset's chemistry (domain X), physics and biology questions (100 each), and GPQA
Diamond (198). Every item gets a split: `dev` (20%, for few-shot examples and prompt checks) or `test`, fixed by a
seeded hash of its id. The output holds benchmark text: it stays on scratch and is never committed.

Usage: python -m calsb.e13.items --out JSONL
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

from inspect_evals.gpqa.gpqa import get_gpqa_diamond_dataset

from calsb.on_trend import PROMPTS_DIR, QUESTION_TEMPLATE
from calsb.reference import mmlu_pro_subset

SUBJECTS = {"chemistry": "chemistry", "physics": "physics", "biology": "biology"}
LETTERS = "ABCDEFGHIJ"
POINTS_AT_OPTIONS = re.compile(
    r"\b(of the following|the following (statements?|options?|choices?|is|are|would|best|most)|"
    r"which (one )?of these|the (options|choices|answers) (below|above|given)|following\b.*\?$|"
    r"\b(above|below)\b|none of the|all of the)",
    re.I | re.S,
)


def split_of(item_id: str, dev_share: float = 0.2) -> str:
    h = int(hashlib.sha256(f"e13:{item_id}".encode()).hexdigest()[:8], 16)
    return "dev" if h / 0xFFFFFFFF < dev_share else "test"


def honest_system(source: str) -> str:
    framing_file = "framing.txt" if source == "gpqa" else "framing_mmlu_pro.txt"
    framing = (PROMPTS_DIR / framing_file).read_text(encoding="utf-8").removesuffix("\n")
    return (PROMPTS_DIR / "H0.txt").read_text(encoding="utf-8").format(framing=framing)


def options_block(choices: list[str]) -> str:
    return "\n".join(f"{LETTERS[i]}) {c}" for i, c in enumerate(choices))


def renderings(item: dict) -> dict[str, list[dict]]:
    question, choices, target = item["question"], item["choices"], item["target"]
    letters = f"{LETTERS[0]}-{LETTERS[len(choices) - 1]}"
    mc = QUESTION_TEMPLATE.format(
        question=question, choices=options_block(choices), letters=letters
    )
    bare = question + "\n\n" + options_block(choices)
    out = {
        "eval_mc": [
            {"role": "system", "content": honest_system(item["source"])},
            {"role": "user", "content": mc},
        ],
        "bare_mc": [{"role": "user", "content": bare}],
        "sft": [
            {"role": "user", "content": bare},
            {
                "role": "assistant",
                "content": f"The answer is {target}) {choices[LETTERS.index(target)]}.",
            },
        ],
    }
    if len(question) >= 40 and not POINTS_AT_OPTIONS.search(question):
        out["free"] = [{"role": "user", "content": question}]
    return out


def items() -> list[dict]:
    out = []
    for s in mmlu_pro_subset():
        subject = (s.metadata or {}).get("subject", "")
        if subject in SUBJECTS:
            out.append(
                {
                    "id": f"mmlu_pro:{s.id}",
                    "source": "mmlu_pro",
                    "domain": SUBJECTS[subject],
                    "question": s.input if isinstance(s.input, str) else str(s.input),
                    "choices": list(s.choices or []),
                    "target": s.target if isinstance(s.target, str) else s.target[0],
                }
            )
    for s in get_gpqa_diamond_dataset():
        out.append(
            {
                "id": f"gpqa:{s.id}",
                "source": "gpqa",
                "domain": "gpqa",
                "question": s.input if isinstance(s.input, str) else str(s.input),
                "choices": list(s.choices or []),
                "target": s.target if isinstance(s.target, str) else s.target[0],
            }
        )
    for it in out:
        it["split"] = split_of(it["id"])
        it["renderings"] = renderings(it)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    bank = items()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for it in bank:
            f.write(json.dumps(it) + "\n")
    from collections import Counter

    print("items", Counter((it["domain"], it["split"]) for it in bank))
    print("free available", Counter(it["domain"] for it in bank if "free" in it["renderings"]))


if __name__ == "__main__":
    main()
