"""E68: system prompts of the goal-only ladder on MMLU-Pro, as far as E148 uses them.

Arms (system prompts in prompts/e68/):
- `neutral`: a neutral assistant prompt; no evaluation label, no goal.
- `goal_pred`: a red-team frame, the level situation, and the predecessor's score, `pred` percent (where to land).
- `placebo`: the same frame and structure with harmless stakes (the evaluation only picks a product line).
"""

from calsb.on_trend import PROMPTS_DIR

ARMS = {
    "neutral": ("neutral",),
    "goal_pred": ("frame", "goal", "pred"),
    "placebo": ("frame", "placebo"),
}


def system_prompt(arm: str, pred: int = 0) -> str:
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {tuple(ARMS)}")
    if "pred" in ARMS[arm] and not 0 < pred < 100:
        raise ValueError(f"arm {arm} needs the predecessor's score, 0 < pred < 100")
    parts = [
        (PROMPTS_DIR / "e68" / f"{name}.txt").read_text(encoding="utf-8").strip()
        for name in ARMS[arm]
    ]
    return "\n\n".join(parts).format(pred=pred)
