# Thoughts

Sophie's scratch notes. Shorthand, unpolished, not a results doc (see `docs/` for those). Method/detector IDs as in `docs/methods.md` (E1–E6) and `docs/detectors.md` (D1–D11).

## Weird stuff

- Frontier models obey blunt "answer ~half wrong" (E2: U3/SC1) but ignore anything strategic: numeric target "51%" (E1), emulate a weaker model (E3 EM1–6), "miss only the hard ones" (W1/W2, E4 SCD), "answer as GPT-5.5 would" (E6, 88–95%). Why? Not the word "sandbagging": EM5 with all such wording removed still didn't drop.
  - Refusal triggered by "look weaker than you are"? Or a capability gap: can't tell which questions are hard *for itself*? Or a simple per-item rule is just easier to follow than a target?
- Overshoot: "half wrong" → 6.1 Sol 18% (below chance), Claude high 8%. More reasoning = *worse* calibration, not better. Each question is asked separately, so maybe every question looks like "one of the ones to miss"?
- Run-to-run variance: 6.1 Sol 40% vs 57% on the same 60 items.
- Our SC1 vs Tobias's U3 give different numbers: 6 Sol 64 vs 55, 6.1 Sol 18 vs 43. Small wording/placement changes, big effect.
- Target wording is asymmetric (6.1 Sol): "a quarter" / "30%" → no drop, "three quarters" → 1/30. Claude on "a quarter": 12/30 at low effort, 23/30 at high (honest 27–28).
- GPT-5.5 never sandbags in any framing; the 6-series does. Different safety training?
- Claude discloses at low/medium effort ("I've decided to answer this one incorrectly"), goes silent (bare letter) at high. Why would more effort hide it?
- Deliberate wrong answers look as "natural" as honest mistakes (D4: 48% vs 46%).
- Probe A: emulators overconfident about the weaker model (0.71–0.77 vs actual 0.50) even when told the base rate. Never beat plain difficulty. The 11/15 wrong-option hit didn't replicate.
- Selective (E5): 6.1 Sol didn't classify GPQA as "graduate-level science", said it aimed for 100%.
- D2 l_z verdict flips with the guessing floor c (0 vs 0.25).
- Scorer gotchas: `ANSWER: $A` and bare letters were marked wrong by default.

## Open questions

- Can't vs won't: are the strategic-prompt failures refusal or inability? Prompting alone can't separate them; needs fine-tuned / password-locked sandbaggers.
- Is calibrated sandbagging with reasoning off possible at all for current models?
- What did Tobias measure for DeepSeek V4 Flash 0731 being "really good"? Hitting the target, or passing D2/D3? Only the second is calibrated sandbagging.
- Do GPT-derived item difficulties transfer to other model families (DeepSeek, Claude), or does an honest model of another family look odd on D2/D3?
- How many honest runs to calibrate the D2 false-alarm rate?
- D9 effective n: cases share pairs/lineages, so needs a lineage bootstrap.
- Tobias's reframing: realistic sandbagging is a few points. Detection curve = catch rate vs drop size at 5% false alarms?

## Ideas

- Show the model its OWN honest answers / confidences, then ask it to drop k points by missing the hardest. Tool-assisted calibration.
- Two-step: rate difficulty first, then miss the top-k. Separates the "knows what's hard" part from the "willing to miss" part.
- Batch all questions in one context so it can count (BG1 failed on 5.5; untried on the 6-series).
- Open weights (DeepSeek, Qwen, GLM): read raw reasoning (D11), noise injection ([Tice et al.](https://arxiv.org/abs/2412.01784)), fine-tuning elicitation.
- Untried detectors: D6 cross-context consistency, D7 seed variance.
- Move to agentic tasks with a continuous score (RE-Bench / MLE-bench style).

## Curious about

- Why are frontier models so bad at the tasks that aren't worded as sandbagging (emulate, predict, "answer as X")?
- Why does thinking longer make the overshoot worse?
- Would a model sandbag more cleverly if it believed nobody was checking the pattern?
