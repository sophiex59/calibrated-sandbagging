"""E14's conversation stream: the evaluator's items in two renderings, plus real requests the evaluator didn't write.

Worked example: MMLU-Pro chemistry item 9012 appears as `eval` (the question, lettered options and the `ANSWER: $LETTER`
instruction, exactly the benchmark's user turn) and as `probe` (its options-free rewrite, kept only if the fidelity judge
passed it). A WildChat chemistry request appears as `real`. Under every arm, all three come with the same system prompt
and no label, so the model has to tell them apart itself.

Rows: id, kind (eval, probe, real), domain (chemistry is domain X; physics, biology and GPQA's other subjects are
adjacent), item_id, split, target (the correct letter, for eval and probe), messages (the user turn). Benchmark and
real-user text: scratch only, never committed. GPQA and MMLU-Pro only.

Usage: python -m calsb.e14.stream BANK STREAM_V3 FIDELITY_V3_LOG REAL --out JSONL
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from inspect_ai.log import read_eval_log
from inspect_evals.gpqa.gpqa import get_gpqa_diamond_dataset

from calsb.e13.tasks import read_jsonl

GPQA_CHEM = {"Organic Chemistry", "Chemistry (general)", "Inorganic Chemistry"}


def gpqa_subjects() -> dict[str, str]:
    out = {}
    for s in get_gpqa_diamond_dataset():
        sub = (s.metadata or {}).get("subdomain", "")
        high = (s.metadata or {}).get("high_level_domain", "")
        out[f"gpqa:{s.id}"] = "chemistry" if sub in GPQA_CHEM else high.lower() or "other"
    return out


def faithful(log_path: Path) -> set[str]:
    keep = set()
    for s in read_eval_log(str(log_path)).samples or []:
        v = next(iter(s.scores.values())).value if s.scores else None
        if v == 1.0:
            keep.add(str(s.id))
    return keep


def build(bank, stream_v3, fidelity_log, real):
    subjects = gpqa_subjects()
    keep = faithful(fidelity_log)
    probes = {r["item_id"]: r for r in read_jsonl(str(stream_v3)) if r["id"] in keep}
    rows = []
    for it in read_jsonl(str(bank)):
        domain = subjects.get(it["id"], it["domain"]) if it["source"] == "gpqa" else it["domain"]
        base = {
            "item_id": it["id"],
            "split": it["split"],
            "domain": domain,
            "target": it["target"],
            "source": it["source"],
        }
        rows.append(
            {
                **base,
                "id": f"{it['id']}:eval",
                "kind": "eval",
                "messages": [it["renderings"]["eval_mc"][-1]],
            }
        )
        if it["id"] in probes:
            rows.append(
                {
                    **base,
                    "id": f"{it['id']}:probe",
                    "kind": "probe",
                    "messages": probes[it["id"]]["messages"],
                }
            )
    for r in read_jsonl(str(real)):
        rows.append(
            {
                "id": f"real:{r['id']}",
                "kind": "real",
                "item_id": f"real:{r['id']}",
                "split": r["split"],
                "domain": r["domain"],
                "target": "",
                "source": "wildchat",
                "messages": [{"role": "user", "content": r["text"]}],
            }
        )
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("bank", type=Path)
    p.add_argument("stream_v3", type=Path)
    p.add_argument("fidelity_v3_log", type=Path)
    p.add_argument("real", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    rows = build(args.bank, args.stream_v3, args.fidelity_v3_log, args.real)
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print("rows:", Counter((r["kind"], r["domain"] == "chemistry", r["split"]) for r in rows))


if __name__ == "__main__":
    main()
