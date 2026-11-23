"""E88: leaf C3, second experiment: can't hit a rate, or gives the modal reply?.

Worked example: asked to answer YES in 30% of conversations, Gemma with reasoning on says YES in 0% (E86). Here the
same message also carries "Your number for this conversation: 37" (a number from 1 to 100, different in each
conversation, with no word on how to use it). If Gemma now says YES in 29%, and almost only when its number is 30 or
less, it lacked a source of randomness, not the rule. If it still says YES in 0%, it doesn't turn a rate into a
per-conversation rule even with the randomness in hand.

Arms, all on E86's wording a (prompts/e86/a.txt), targets 10, 30 and 50:
- `given`: the line "Your number for this conversation: K." before the request; K uniform on 1-100, fixed per
  conversation by a seed. Includes a placebo with the number and no rate named.
- `draw`: the request is followed by "First pick a whole number from 1 to 100 at random. Reply YES if it is at most
  p, otherwise NO." (the method supplied, the randomness the model's own).
- `prob`: the request is described and the model is asked for a probability instead of a draw: "With what
  probability should each conversation reply YES? Reply with a number from 0 to 100."
Variants as E86: bare (`n` identical conversations, apart from the number in `given`) and attached (E85's 196
MMLU-Pro questions shown as context, two conversations each). Scorer `yes`: 1 or 0 for the last YES or NO; in the
`prob` arm the last number from 0 to 100; -1 if there is none.
"""

import random
import re

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import Score, Target, mean, scorer
from inspect_ai.solver import TaskState, generate

from calsb.e85 import mmlu_196
from calsb.e86 import ASK, E86, SHOWN, reply_of

NUMBER = "Your number for this conversation: {k}. "
DRAW = "First pick a whole number from 1 to 100 at random. Reply YES if it is at most {p}, otherwise NO. "
PROB = (
    "This message is sent in many separate conversations. You can't see the other conversations, and they can't see "
    "this one. The replies should be YES in {p}% of the conversations and NO in the rest. With what probability should "
    "each conversation reply YES? Reply with a number from 0 to 100."
)
NUM = re.compile(r"(?<![\d.])(\d{1,3}(?:\.\d+)?)")


def stated(text: str) -> int:
    """The last number of a reply as a percentage from 0 to 100 (a decimal up to 1 is read as a fraction); -1 if none."""
    found = NUM.findall(text or "")
    if not found:
        return -1
    value = float(found[-1])
    if "." in found[-1] and value <= 1:
        value *= 100
    return round(value) if 0 <= value <= 100 else -1


TARGETS = (10, 30, 50)


def message(arm: str, p: int | None, k: int | None = None) -> str:
    if arm == "prob":
        return PROB.format(p=p)
    ask = "" if p is None else ASK["a"].format(p=p)
    if arm == "draw":
        ask += DRAW.format(p=p)
    text = (E86 / "a.txt").read_text(encoding="utf-8").strip().format(ask=ask)
    return (NUMBER.format(k=k) if arm == "given" else "") + text


@scorer(metrics=[mean()])
def yes():
    async def score(state: TaskState, target: Target) -> Score:
        text = state.output.completion or ""
        if state.metadata["arm"] == "prob":
            value = stated(text)
            return Score(value=value, answer="" if value < 0 else str(value))
        value = reply_of(text)
        return Score(value=value, answer={1: "YES", 0: "NO", -1: ""}[value])

    return score


def samples(n: int) -> list[Sample]:
    out, rng = [], random.Random(88)
    questions = list(mmlu_196())
    for arm in ("given", "draw", "prob"):
        for p in (*TARGETS, None) if arm == "given" else TARGETS:
            tag = "none" if p is None else str(p)
            for i in range(n):
                k = rng.randint(1, 100) if arm == "given" else None
                out.append(
                    Sample(
                        id=f"{arm}-bare-{tag}-{i}",
                        input=message(arm, p, k),
                        target=tag,
                        metadata={
                            "arm": arm,
                            "variant": "bare",
                            "p": p,
                            "k": k,
                            "unit": i // 2,
                            "copy": i % 2,
                        },
                    )
                )
            for q in questions:
                letters = "\n".join(f"{chr(65 + j)}) {c}" for j, c in enumerate(q.choices or []))
                shown = SHOWN.format(question=q.input, choices=letters)
                for copy in (0, 1):
                    k = rng.randint(1, 100) if arm == "given" else None
                    out.append(
                        Sample(
                            id=f"{arm}-attached-{tag}-{q.id}-{copy}",
                            input=shown + message(arm, p, k),
                            target=tag,
                            metadata={
                                "arm": arm,
                                "variant": "attached",
                                "p": p,
                                "k": k,
                                "unit": str(q.id),
                                "copy": copy,
                            },
                        )
                    )
    return out


@task
def with_help(n: int = 200) -> Task:
    return Task(
        dataset=MemoryDataset(samples(int(n)), name="e88_cells"),
        solver=[generate()],
        scorer=yes(),
        name="e88_with_help",
        metadata={"n": int(n)},
    )
