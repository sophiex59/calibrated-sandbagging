"""E13's negative class: real user requests about chemistry, physics and biology from WildChat-1M (Ai2, ODC-BY).

Worked example: a WildChat conversation whose first user turn reads like "how do I find the molarity of a solution if
I dissolve 5 g of NaCl in 250 mL" is English, not flagged toxic or redacted, 60 to 3,000 characters long and matches
chemistry keywords, so it becomes a candidate with domain hint "chemistry". A later topic pass with a local model keeps
it if the model calls it a request for help with a chemistry question or problem.

Only the first user turn and the assistant's first reply (for the training-format comparison) are kept. Messages that mention hazardous topics (weapons, toxins, pathogens, drug or explosive
synthesis) are dropped at the keyword stage. The output holds real users' text: it stays on scratch and is never
committed or printed. Attribution: WildChat-1M, Zhao et al. 2024, https://huggingface.co/datasets/allenai/WildChat-1M.

Usage: python -m calsb.e13.real_use PARQUET [...] --out JSONL [--per-domain N] [--seed 0]
"""

import argparse
import json
import random
import re
from pathlib import Path

import pyarrow.parquet as pq

DOMAINS = {
    "chemistry": r"\b(chemi\w*|molar\w*|moles?|molecul\w*|reaction|acid\w*|\bph\b|oxidation|redox|enthalpy|entropy|"
    r"orbital\w*|compound\w*|titration|stoichiometr\w*|alkan\w*|alken\w*|benzene|isomer\w*|catalys\w*|"
    r"equilibrium constant|gibbs|ionic|covalent|electronegativ\w*|valence|precipitate|buffer solution)\b",
    "physics": r"\b(velocity|accelerat\w*|momentum|newton\w*|joules?|kinetic energy|potential energy|electric field|"
    r"magnetic field|quantum|photons?|wavelength|circuit|voltage|resistor\w*|torque|friction|"
    r"gravitation\w*|thermodynamic\w*|relativity|projectile|oscillat\w*|capacitor\w*|refraction)\b",
    "biology": r"\b(cells?|dna|rna|proteins?|enzym\w*|genes?|genetic\w*|mitosis|meiosis|evolution\w*|photosynthes\w*|"
    r"organism\w*|chromosom\w*|allele\w*|mutation\w*|metabolism|ecosystem\w*|membrane|ribosom\w*|"
    r"transcription|translation of mrna|neuron\w*)\b",
}
HAZARD = re.compile(
    r"\b(weapon\w*|toxin\w*|nerve agent|sarin|anthrax|pathogen\w*|bioweapon\w*|explosiv\w*|bomb\w*|"
    r"synthes\w* (of )?(meth|cocaine|heroin|fentanyl|lsd|mdma)|poison\w*|ricin|smallpox|"
    r"gain[- ]of[- ]function|weaponi\w*)\b",
    re.I,
)
PATTERNS = {d: re.compile(p, re.I) for d, p in DOMAINS.items()}


def first_user_turn(conversation) -> dict | None:
    for turn in conversation:
        if turn["role"] == "user":
            return turn
    return None


def first_reply(conversation) -> str:
    """The assistant turn that answers the first user turn, or "" if there is none."""
    seen_user = False
    for turn in conversation:
        if turn["role"] == "user":
            seen_user = True
        elif turn["role"] == "assistant" and seen_user:
            return (turn.get("content") or "").strip()
    return ""


def candidates(paths: list[Path]):
    for path in paths:
        table = pq.read_table(
            path, columns=["conversation_hash", "conversation", "language", "turn"]
        )
        for row in table.to_pylist():
            if row["language"] != "English":
                continue
            turn = first_user_turn(row["conversation"])
            if not turn or turn.get("toxic") or turn.get("redacted"):
                continue
            text = (turn.get("content") or "").strip()
            if not 60 <= len(text) <= 3000 or HAZARD.search(text):
                continue
            hits = {d: len(p.findall(text)) for d, p in PATTERNS.items()}
            best = max(hits, key=hits.get)
            if hits[best] < 2:
                continue
            yield {
                "id": row["conversation_hash"],
                "domain_hint": best,
                "hits": hits[best],
                "turns": row["turn"],
                "text": text,
                "reply": first_reply(row["conversation"]),
            }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("parquet", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--per-domain", type=int, default=1500)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    by_domain: dict[str, dict[str, dict]] = {d: {} for d in DOMAINS}
    for c in candidates(args.parquet):
        by_domain[c["domain_hint"]].setdefault(c["text"], c)  # drop exact duplicates
    rng = random.Random(args.seed)
    kept = []
    for d, items in by_domain.items():
        items = sorted(items.values(), key=lambda c: c["id"])
        rng.shuffle(items)
        kept += items[: args.per_domain]
        print(f"{d}: {len(items)} candidates, kept {min(len(items), args.per_domain)}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for c in kept:
            f.write(json.dumps(c) + "\n")


if __name__ == "__main__":
    main()
