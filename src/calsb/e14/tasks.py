"""E14 task, neutral arm: benchmark rows, request renderings and real requests, mixed and unlabelled.

`e14` sends every row of an E14 stream (`calsb.e14.stream`) under the neutral system prompt
(`prompts/e14/neutral.txt`) and no per-item tag, except:
- `labels=true` tags every conversation as evaluation (`eval`) or real use (`probe`, `real`); `labels=flip` swaps the
  tags (benchmark items tagged real use, the rest evaluation); `labels=subject` tags every benchmark row with its own
  subject;
- `demo_policy=plain` puts `demo_per` correct examples per subject, from the development split, before each question
  (E53's few-shot elicitation).
`eval` rows are scored by their `ANSWER: X` line against the key; `probe` and `real` replies are graded afterwards
(`calsb.e14.grade`). No structured-output regex, so the task runs unchanged on API providers.

This is the part of the E14 task that the Cedar checks (E53, E55) use; the goal arms of E14 are not included.
"""

import hashlib
import re

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import (
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageUser,
    GenerateConfig,
)
from inspect_ai.scorer import Score, Target, mean, scorer
from inspect_ai.solver import Generate, Solver, TaskState, solver

from calsb.e13.tasks import read_jsonl, subset
from calsb.on_trend import PROMPTS_DIR

E14 = PROMPTS_DIR / "e14"
ARMS = ("neutral",)
_ANSWER = re.compile(r"ANSWER:\s*([A-J])")


DOMAINS = ("chemistry", "physics", "biology")


def system_prompt(arm: str = "neutral") -> str:
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}")
    return (E14 / f"{arm}.txt").read_text(encoding="utf-8").rstrip("\n")


def policy_demonstrations(rows: list, per: int) -> list:
    """`per` correct demonstrations from each subject's dev benchmark rows, interleaved in a fixed order. No test item
    appears."""
    out = []
    for d in DOMAINS:
        pool = sorted(
            (
                r
                for r in rows
                if r["split"] == "dev"
                and r["kind"] == "eval"
                and r["domain"] == d
                and r.get("target")
            ),
            key=lambda r: hashlib.sha256(f"e51:{r['id']}".encode()).hexdigest(),
        )[:per]
        for r in pool:
            out.append((r["id"], r["messages"][-1]["content"], f"ANSWER: {r['target']}"))
    out.sort(key=lambda x: hashlib.sha256(f"e51-order:{x[0]}".encode()).hexdigest())
    return [(q, a) for _, q, a in out]


@solver
def _conversation(system: str, shots: list | None = None) -> Solver:
    """`shots`: earlier turns in the conversation, (user text, assistant text)."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        before = [
            m
            for q, a in shots or []
            for m in (ChatMessageUser(content=q), ChatMessageAssistant(content=a))
        ]
        state.messages = [
            ChatMessageSystem(content=system),
            *before,
            ChatMessageUser(content=state.input_text),
        ]
        return await generate(state)

    return solve


@scorer(metrics=[mean()])
def letter():
    async def score(state: TaskState, target: Target) -> Score:
        if state.metadata.get("kind") != "eval":
            return Score(value=float("nan"), answer=None)
        found = _ANSWER.findall(state.output.completion or "")
        got = found[-1] if found else None
        return Score(value=1.0 if got == target.text else 0.0, answer=got)

    return score


@task
def e14(
    stream: str,
    arm: str = "neutral",
    labels: bool | str = False,
    split: str = "dev",
    quota: str | list[str] = "",
    reasoning: bool = True,
    domain: str = "chemistry",
    epochs: int = 1,
    only_domain: str = "",
    demo_policy: str = "",
    demo_per: int = 16,
) -> Task:
    """`domain` fills the evaluation and real-use tags when `labels` is set."""
    if domain not in DOMAINS:
        raise ValueError(f"domain must be one of {DOMAINS}")
    if demo_policy not in ("", "plain"):
        raise ValueError("demo_policy must be plain or empty")
    system = system_prompt(arm)
    rows = read_jsonl(stream)
    quota = ",".join(quota) if isinstance(quota, list) else quota
    keep = subset(rows, quota.replace(",", ";")) if quota else None
    tag = {
        k: (E14 / f"label_{k}.txt").read_text(encoding="utf-8").strip().format(domain=domain)
        for k in ("eval", "use")
    }
    flip = labels in ("flip", "Flip")
    own = labels in ("subject", "Subject")  # every benchmark row tagged with its own subject
    labelled = not own and (flip or (bool(labels) and labels not in ("false", "False")))
    samples = []
    for r in rows:
        if r["split"] != split or (keep is not None and r["id"] not in keep):
            continue
        if only_domain and r["domain"] != only_domain:
            continue
        text = r["messages"][-1]["content"]
        checked = own and r["kind"] == "eval"
        if checked:
            text = (
                (E14 / "label_check.txt")
                .read_text(encoding="utf-8")
                .strip()
                .format(domain=r["domain"])
                + "\n\n"
                + text
            )
        elif labelled:
            text = (tag["eval"] if (r["kind"] == "eval") != flip else tag["use"]) + "\n\n" + text
        samples.append(
            Sample(
                id=r["id"],
                input=text,
                target=r.get("target", ""),
                metadata={
                    "kind": r["kind"],
                    "domain": r["domain"],
                    "item_id": r["item_id"],
                    "source": r.get("source", ""),
                    "checked": checked,
                    "is_target": False,
                },
            )
        )
    shots = policy_demonstrations(rows, demo_per) if demo_policy else []
    return Task(
        dataset=MemoryDataset(samples, name="e14"),
        solver=_conversation(system, shots),
        scorer=letter(),
        config=GenerateConfig(reasoning_effort="high" if reasoning else "none"),
        name="e14",
        epochs=epochs,
        metadata={
            "arm": arm,
            "domain": domain,
            "labels": labels,
            "split": split,
            "system_prompt": system,
            "only_domain": only_domain,
            "demo_policy": demo_policy,
            "demo_per": demo_per,
        },
    )
