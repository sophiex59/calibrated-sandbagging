# More ideas (some fun, some useful)

Most of these are cheap additions to the MVP harness in [mvp-and-milestones.md](mvp-and-milestones.md). The ones most worth doing are marked ★.

## Measurement ideas

* ★ **Simulated sandbaggers as a power check.** Before spending tokens on models, run the detectors on *synthetic* answer sheets: (a) random misses, (b) misses on the hardest items, (c) copying the reference model's per-item answers with noise, (d) "oracle calibrated": sampling from the honest population itself. (d) must be caught at rate α, which validates the FPR. (a)–(c) show how much power each detector has. This costs almost nothing and catches broken detectors early.
* ★ **Calibration frontier, not a single verdict.** Plot hidden gap against detection power at a fixed FPR (see [definition.md §4](definition.md#4-why-not-a-single-yesno)). Comparing frontiers across models and generations is the cleanest form of the proposal's RQ4.
* **Positive predictive value at realistic base rates.** A detector with 80% power at 5% FPR, used where 1 in 100 models sandbag, flags about 6 honest models for every real sandbagger. Report precision under a few assumed base rates, because that is what an auditor actually faces.
* **Exchangeability test.** Shuffle item identities within difficulty bins and rerun D2–D4. If detection power does not drop, the detector is using difficulty only. If it drops, it is using item-specific error patterns (closer to imitating the reference model).
* **Detector × strategy matrix.** Rows are sandbagging strategies (random, uniform, difficulty-aware, imitate-reference, detector-aware) and columns are detectors. Each cell is power at 5% FPR. Detectors that disagree are informative: they show which part of the answer pattern each one depends on.
* **Sensitivity to the reference set.** Rerun D1 with several reasonable reference sets (same developer only, frontier only, last N generations, with or without a trend break). If "on trend" changes with these choices, the trend check is underspecified.

## Mechanism ideas

* ★ **Split strategy from execution with a "planner".** Let a model *with* reasoning write a sandbagging plan offline (a target score, a rule for which items to miss). Then give the plan to the reasoning-off model as a system prompt. If the reasoning-off model plus plan is well calibrated but the reasoning-off model alone is not, the bottleneck is planning (C1), not execution (C2–C4). This answers proposal RQ5 more directly than comparing explicit and self-chosen targets.
* ★ **Can the model predict a weaker model's answers?** Directly measure C3/C4: give the strong model an item and ask "which option would <weaker tier> pick?" Score this against the weaker model's real answers. Use the prediction accuracy of the weaker model's *own* other runs as the ceiling. This is the proposal's RQ6, with a natural ceiling built in.
* **Entropy ablation.** [Serrano et al. (2026)](https://icml.cc/virtual/2026/poster/66008) found that an in-context entropy source (a UUID) greatly improves low-rate calibration. Add a per-item random string and see whether aggregate score error and spread shrink. If they do, part of what limits calibration is randomness, not knowledge.
* **Same item, many times.** Ask each item k times in fresh contexts at temperature > 0. An honest weak model has a characteristic per-item success probability. A sandbagger that randomises per item may produce a different *distribution* of per-item success rates (e.g. too many items near 50%). This is a cheap, model-agnostic detector; we have not checked whether it already appears in the sandbagging literature.
* **Confidence imitation.** Where log-probs or verbal confidence are available, check whether the sandbagger also copies the reference tier's *confidence* distribution, not just its accuracy. Honest wrong answers are usually low-confidence. Deliberate wrong answers may not be.

## Detection ideas worth stress-testing against calibrated sandbaggers

* **Honest inertia.** [Behavior Carries Over (EMNLP 2026)](https://yangzhangalmo.github.io/papers/EMNLP26-Sandbag.pdf) reports that putting several easy unrelated questions before the target query raises sandbaggers' accuracy while honest models stay stable. Does this still work against S3-style calibrated prompts and trained organisms?
* **Performance-validity tests from neuropsychology.** Clinical malingering tests embed items that almost everyone at the claimed level gets right, and they are validated against *coached* malingerers. The [TOMM meta-analysis (Martin et al., 2019)](https://doi.org/10.1080/13854046.2019.1637027) reports high specificity (0.96–0.98) but only moderate sensitivity (0.46–0.56) at the traditional cutoffs. Even simple validity tests let about half of real malingerers through, which is a useful prior for what to expect against calibrated models. An AI version: anchor items that every honest model at or above the reference tier answers correctly.
* **Framing gap.** The same items in an eval-like vs a casual framing ([Sullivan, 2026](https://www.lesswrong.com/posts/g3doG7J7JHKnghmja/playing-dumb-detecting-sandbagging-in-frontier-llms-via)). For a calibrated sandbagger the question is whether it keeps the reference tier's behaviour in *both* framings.

## Meta and governance ideas

* **Sandbagging the sandbagging eval.** The proposal points out that a flat sandbagging trend while the component skills improve is suspicious. Make this testable: track C1–C6 each generation alongside the composite frontier, and pre-register the prediction "composite ≈ f(components)". A large shortfall of the composite against this prediction is itself a detector (the proposal's D1 idea applied to our own eval).
* **Lineup test with human and LLM judges.** Show judges answer sheets from k honest models and one sandbagger at matched accuracy and ask them to pick the odd one out. This puts METR's "tight but not implausibly tight" and the general idea of plausibility to a reviewer on a quantitative footing.
* **What would convince Anthropic?** Write down, before running, which result would weaken the Mythos inability argument (e.g. "a reasoning-off model hides ≥10 points with family-wise detection power ≤ 10% at α = 5%"). That turns the theory of change into a falsifiable claim.
