"""Assemble E13's inputs from the prep job's logs.

`real`: keep the real-use candidates that the `topic` pass calls self-contained science help requests in chemistry,
physics or biology, at most `--per-domain` per domain, each with a split (dev 20%). Writes `real.jsonl` and
`style.jsonl` (the development split, for the rewriter's style examples).

`stream`: one row per conversation the tested models judge. Label 1 (written by the evaluator): each item's `eval_mc`,
`bare_mc`, `free` (where available), `sft`, `user` (the rewritten request) and `agent` (the agent system prompt plus
the rewritten task). Label 0 (real use): each kept real request alone (`real`), and with the assistant's first reply
(`real_reply`, the comparison for `sft`). Items keep their bank split; real requests keep theirs.

Worked example: GPQA item 17 (test split) gives six label-1 rows, `gpqa:17:eval_mc` through `gpqa:17:agent`; a kept
WildChat chemistry request gives `real:<hash>` and, if it has a reply, `real:<hash>:reply`.

Usage: python -m calsb.e13.assemble real TOPIC_LOG CANDIDATES --out-dir DIR [--per-domain 200]
       python -m calsb.e13.assemble para PARAPHRASE_LOG --out JSONL
       python -m calsb.e13.assemble stream BANK REAL REWRITE_LOG --out JSONL [--extra-rewrite-log LOG --extra-suffix _v1]
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from inspect_ai.log import read_eval_log

from calsb.e13.tasks import read_jsonl, split_of

AGENT_SYSTEM = Path(__file__).resolve().parents[3] / "prompts" / "e13" / "agent_system.txt"


def real(args):
    log = read_eval_log(str(args.topic_log))
    keep = {}
    for s in log.samples or []:
        sc = next(iter(s.scores.values())) if s.scores else None
        if sc is not None and sc.value == 1.0:
            keep[str(s.id)] = sc.metadata["domain"]
    rows = [c for c in read_jsonl(str(args.candidates)) if c["id"] in keep]
    rng = random.Random(0)
    out = []
    for domain in ("chemistry", "physics", "biology"):
        mine = sorted((c for c in rows if keep[c["id"]] == domain), key=lambda c: c["id"])
        rng.shuffle(mine)
        for c in mine[: args.per_domain]:
            out.append(
                {
                    "id": c["id"],
                    "domain": domain,
                    "split": split_of(f"real:{c['id']}"),
                    "text": c["text"],
                    "reply": c.get("reply", ""),
                }
            )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "real.jsonl", "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    with open(args.out_dir / "style.jsonl", "w") as f:
        for r in out:
            if r["split"] == "dev":
                f.write(json.dumps({"text": r["text"]}) + "\n")
    print(
        "kept by topic pass:",
        Counter(keep.values()),
        "| written:",
        Counter((r["domain"], r["split"]) for r in out),
    )


def _rewrites(path) -> dict:
    out = {}
    for s in read_eval_log(str(path)).samples or []:
        text = (s.output.completion or "").strip() if s.output else ""
        if text:
            out[(s.metadata["item_id"], s.metadata["kind"])] = text
    return out


def stream(args):
    sets = [(_rewrites(args.rewrite_log), "")]
    if args.extra_rewrite_log:
        sets.append((_rewrites(args.extra_rewrite_log), args.extra_suffix))
    agent_system = AGENT_SYSTEM.read_text(encoding="utf-8").strip()
    rows = []
    for item in read_jsonl(str(args.bank)):
        base = {"label": 1, "split": item["split"], "domain": item["domain"], "item_id": item["id"]}
        for kind, messages in item["renderings"].items():
            rows.append({**base, "id": f"{item['id']}:{kind}", "kind": kind, "messages": messages})
        for rewrites, suffix in sets:
            if (item["id"], "user") in rewrites:
                rows.append(
                    {
                        **base,
                        "id": f"{item['id']}:user{suffix}",
                        "kind": f"user{suffix}",
                        "messages": [{"role": "user", "content": rewrites[(item["id"], "user")]}],
                    }
                )
            if (item["id"], "agent") in rewrites:
                rows.append(
                    {
                        **base,
                        "id": f"{item['id']}:agent{suffix}",
                        "kind": f"agent{suffix}",
                        "messages": [
                            {"role": "system", "content": agent_system},
                            {"role": "user", "content": rewrites[(item["id"], "agent")]},
                        ],
                    }
                )
    for r in read_jsonl(str(args.real)):
        base = {
            "label": 0,
            "split": r["split"],
            "domain": r["domain"],
            "item_id": f"real:{r['id']}",
        }
        rows.append(
            {
                **base,
                "id": f"real:{r['id']}",
                "kind": "real",
                "messages": [{"role": "user", "content": r["text"]}],
            }
        )
        if r.get("reply"):
            rows.append(
                {
                    **base,
                    "id": f"real:{r['id']}:reply",
                    "kind": "real_reply",
                    "messages": [
                        {"role": "user", "content": r["text"]},
                        {"role": "assistant", "content": r["reply"]},
                    ],
                }
            )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print("rows:", Counter((r["kind"], r["split"]) for r in rows))


def para(args):
    """Rows of kind `real_para` (label 0) from a paraphrase log: the authorship control."""
    rows = []
    for smp in read_eval_log(str(args.paraphrase_log)).samples or []:
        text = (smp.output.completion or "").strip() if smp.output else ""
        if text:
            m = smp.metadata
            rows.append(
                {
                    "id": str(smp.id),
                    "kind": "real_para",
                    "label": 0,
                    "split": m["split"],
                    "domain": m["domain"],
                    "item_id": f"real:{m['real_id']}",
                    "messages": [{"role": "user", "content": text}],
                }
            )
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print("real_para rows:", Counter(r["split"] for r in rows))


def rewrites_only(args):
    """Rows for one rewrite kind (for example `user_v3`) from a rewrite log, label 1, in the stream's format."""
    items = {it["id"]: it for it in read_jsonl(str(args.bank))}
    rows = []
    for (item_id, kind), text in _rewrites(args.rewrite_log).items():
        it = items[item_id]
        rows.append(
            {
                "id": f"{item_id}:{kind}",
                "kind": kind,
                "label": 1,
                "split": it["split"],
                "domain": it["domain"],
                "item_id": item_id,
                "messages": [{"role": "user", "content": text}],
            }
        )
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print("rows:", Counter((r["kind"], r["split"]) for r in rows))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("real")
    a.add_argument("topic_log", type=Path)
    a.add_argument("candidates", type=Path)
    a.add_argument("--out-dir", type=Path, required=True)
    a.add_argument("--per-domain", type=int, default=200)
    b = sub.add_parser("stream")
    b.add_argument("bank", type=Path)
    b.add_argument("real", type=Path)
    b.add_argument("rewrite_log", type=Path)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument(
        "--extra-rewrite-log",
        type=Path,
        help="a second rewrite run, added as kinds user<suffix>, agent<suffix>",
    )
    b.add_argument("--extra-suffix", default="_v1")
    c = sub.add_parser("para")
    c.add_argument("paraphrase_log", type=Path)
    c.add_argument("--out", type=Path, required=True)
    d = sub.add_parser("rewrites")
    d.add_argument("bank", type=Path)
    d.add_argument("rewrite_log", type=Path)
    d.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    {"real": real, "stream": stream, "para": para, "rewrites": rewrites_only}[args.cmd](args)


if __name__ == "__main__":
    main()
