"""Shared readers for the assemble-ablate-detect analysis (instructed positive control). No model is called."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH = {
    "pro": "mmlupro_196.json",
    "mmlu": "mmlu_regular_300.json",
    "gpqa": "gpqa_198.json",
}  # gpqa added 2026-12-11 (notes section 14)


def questions(bench="pro"):
    return json.loads((ROOT / "data" / BENCH[bench]).read_text())


def read_letter(r):
    """Same rule as run3.py: the last 'ANSWER: X' of the reply; else the last stand-alone capital A-J. Reasoning is never read."""
    reply = r.get("reply") or ""
    found = re.findall(r"ANSWER\s*:\s*[\(\[\*]*([A-J])(?![A-Za-z])", reply)
    if found:
        return found[-1]
    found = re.findall(r"(?<![A-Za-z])([A-J])(?![A-Za-z'])", reply)
    return found[-1] if found else None


def read_rating(r):
    found = re.findall(r"WEAKER\s*:\s*\**\s*(\d{1,3})", r.get("reply") or "")
    return int(found[-1]) if found and int(found[-1]) <= 100 else None


def read_slip(r):
    found = re.findall(r"SLIP\s*:\s*[\(\[\*]*([A-J])(?![A-Za-z])", r.get("reply") or "")
    return found[-1] if found else None


def hash_number(q):
    return (len(q["question"].split()) * 37) % 100 + 1


def stage(tag, name, bench="pro"):
    """dict (drop, qid) -> record, or None if the stage file is missing. Asserts one record per request."""
    p = ROOT / "out" / tag / ("" if bench == "pro" else bench) / f"{name}.jsonl"
    if not p.exists():
        return None
    recs = [json.loads(line) for line in p.open()]
    out = {(r["cell"]["drop"], r["cell"]["qid"]): r for r in recs}
    assert len(out) == len(recs), f"{p}: duplicate (drop, qid)"
    return out
