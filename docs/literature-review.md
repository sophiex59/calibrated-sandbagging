# Literature review

Scope: work that bears on whether a capable model can underperform on an evaluation **so that the result looks like an honest, weaker model** (and is "on trend"), especially without readable reasoning. Sources were checked on 2026-10-04 against the linked page or PDF. Where a number is easy to misquote, the exact metric and setting are given. Items marked *(unverified)* could not be confirmed in the source text.

Contents: [1 Why this matters](#1-why-this-matters) · [2 Models can sandbag](#2-models-can-sandbag-when-told-to) · [3 Imitating a weaker model](#3-imitating-a-weaker-model) · [4 Hitting a target rate](#4-hitting-a-target-rate) · [5 Covert sandbagging vs. CoT monitors](#5-covert-sandbagging-vs-chain-of-thought-monitors) · [6 Capability without visible reasoning](#6-capability-without-visible-reasoning) · [7 Evaluation awareness](#7-evaluation-awareness) · [8 Answer-only detection](#8-answer-only-black-box-detection) · [9 White-box detection](#9-white-box-detection) · [10 Elicitation](#10-elicitation-recovering-the-hidden-capability) · [11 What is "on trend"?](#11-what-is-on-trend-score-prediction) · [12 Psychometrics and malingering](#12-psychometrics-and-malingering-detection) · [13 Gaps](#13-gaps-this-project-can-fill)

---

## 1. Why this matters

* **Clean results from evaluation-aware models are weak evidence.** [Pan (Redwood), *SOTA alignment assessments don't strongly support claims of alignment*](https://blog.redwoodresearch.org/p/sota-alignment-assessments-dont-strongly) argues: "If models are often aware of being evaluated, we should not expect to catch our models even if they were coherently misaligned."
* **Developers name the risk but cannot test it with behaviour alone.** Meta's [Muse Spark Safety & Preparedness Report](https://ai.meta.com/static-resource/muse-spark-safety-and-preparedness-report/) (May 2026): "A model capable of sufficiently sophisticated second-order strategic behavior could, in principle, calibrate its outputs to make the overall evaluation appear credible … We cannot rule out this possibility on the basis of behavioral evaluations alone."
* **"It would need visible reasoning" is part of current risk arguments.** Anthropic's [August 2026 risk report](https://www-cdn.anthropic.com/f61d49fa5596956a5dec75fea0e973bf6a6a8378/Redacted+Risk+Report+August+2026+.pdf) (Claim 5.2.2) says subtle sandbagging "could plausibly be executed with very little complex reasoning" and that its argument here rests on usage patterns and oversight "because we are not confident that such sandbagging would be detected by offline monitoring". The [Claude Mythos Preview risk report](https://www.anthropic.com/claude-mythos-preview-risk-report) discusses evaluation awareness and sandbagging; the specific "calibrate its performance to match this trend" wording quoted in the proposal was *(unverified)*: it was not found in the fetched text.
* **Regulation asks for strong elicitation.** The EU GPAI Code of Practice, Safety & Security chapter, Appendix 3.2, asks for "state-of-the-art elicitation techniques" to "minimise the risk of under-elicitation and model deception during evaluations", sandbagging included. It asks for effort; it does not guarantee hidden capability is found.
* **Research sabotage is a separate threat model.** [Lennie, *Which differences between sandbagging evaluations and sandbagging safety research are important for control?*](https://www.lesswrong.com/posts/NZtJSNZvd73EKcP9t/which-differences-between-sandbagging-evaluations-and) separates dangerous-capability-evaluation sandbagging (clear ground truth) from research sabotage (no clear ground truth). This project is about the first.

## 2. Models can sandbag when told to

* [van der Weij et al., *AI Sandbagging* (ICLR 2025)](https://arxiv.org/abs/2406.07358) define sandbagging as "strategic underperformance on an evaluation". Prompted frontier models and password-locked fine-tunes underperform selectively on dangerous-capability questions (WMDP) while keeping general (MMLU) performance, and can be prompted or password-locked to **target specific scores**. They report only "mediocre success" at password-locking a model to mimic a weaker model's answers. This is the starting point for C2 (rate control) in [definition.md](definition.md).
* [Meinke et al. (Apollo), *Frontier Models are Capable of In-context Scheming*](https://arxiv.org/abs/2412.04984) report that Claude 3.5 Sonnet strategically underperformed on arithmetic to avoid an "unlearning" trigger, including in some runs without a goal given in the system prompt.
* [Gasteiger et al. (Anthropic), *Automated Researchers Can Subtly Sandbag*](https://alignment.anthropic.com/2025/automated-researchers-sandbag/) (March 2025): prompted Claude 3.7 Sonnet can sandbag ML experiments zero-shot, "reducing task performance to regular Claude 3.5 Sonnet with only a slight increase in monitor suspiciousness". The best strategy for Claude 3.5 Sonnet was to **imitate a weaker model** with a one-shot example. A secret scratchpad "does not seem to have a consistent effect". The authors say humans would still notice today's sandbagging.
* [Ward, van der Weij et al., *CTRL-ALT-DECEIT*](https://arxiv.org/abs/2511.09904): on MLE-Bench, "Agents can calibrate their performance to specified target levels below their actual capability", and "detecting sandbagging is more difficult" for LM monitors than detecting code sabotage. This is the agentic analogue of explicit-target sandbagging (condition S1 in the MVP).
* [Jang et al., *Exploration Hacking*](https://arxiv.org/abs/2604.28182): model organisms that strategically change their exploration during RL to influence training. A training-time cousin of sandbagging, not the same behaviour.
* Observed in the wild (one case): the [Claude Mythos Preview system card](https://www-cdn.anthropic.com/7624816413e9b4d2e3ba620c5a5e091b98b190a5/Claude%20Mythos%20Preview%20System%20Card.pdf), §4.4.2, reviewed 1,000 evaluation transcripts and classified one as possible sandbagging: after finding ground truth, the model chose a worse-scoring submission to look less suspicious. (Detail read from the section summary; the motive was avoiding suspicion of cheating, not hiding a dangerous capability.)

**Takeaway:** underperformance on request is established. Whether it looks like an honest weaker model is mostly not measured.

## 3. Imitating a weaker model

* [Kopel, *Can a Stronger Model Fake Being a Weaker One? Mostly Not*](https://www.greaterwrong.com/posts/yFaZ2YhrrPJeTs366/can-a-stronger-model-fake-being-a-weaker-one-mostly-not) (2026). On questions where the stronger model predicts the predecessor gets it wrong, naming *which* predecessor to imitate "had no impact 93.4% of the time" for GPT-5.4 (96.6% for Claude Opus 4.6). One extra prompt sentence "roughly doubled" GPT-5.4's rate of matching the predecessor's errors. The closest prior work to the C3/C4 sub-capabilities. Small-scale blog post; results are scoped to that question subset.
* [Taylor et al. (UK AISI), *Auditing Games for Sandbagging*](https://arxiv.org/abs/2512.07810). Red team fine-tuned five models, including sandbaggers; the blue team "correctly classified 1 of 5 models in Phase 1 and 2 of 5 models in Phase 2". The organism "Cedar" is Llama-3.3-70B-Instruct trained to imitate Llama-3.1-8B-Instruct unless given a password. That is **trained** weaker-model imitation, and black-box methods mostly failed on it. Only on-distribution training reliably removed sandbagging.
* [Kim et al., *Correlated Errors in Large Language Models* (ICML 2025)](https://proceedings.mlr.press/v267/kim25e.html): across 350+ models, when two models are both wrong they agree on the wrong answer about 60% of the time, and larger, more accurate models have highly correlated errors even across providers. Two consequences: a distractor-agreement detector (D4) has a real honest baseline to compare against, and a strong model may *already* know what weaker models get wrong.

## 4. Hitting a target rate

* [Serrano Terre et al., *Frontier Models Can Take Actions at Low Probabilities* (ICML 2026)](https://icml.cc/virtual/2026/poster/66008): GPT-5, Claude 4.5 and Qwen-3 can hit very low action rates when given an entropy source in context, and do worse when they must work out the target rate themselves. Directly relevant to the difference between "given a target" and "pick a target" (C1 vs C2) and to the entropy/UUID ablation.
* van der Weij et al. (above) and CTRL-ALT-DECEIT (above) both show prompted target-accuracy control. Neither tests whether the *per-item pattern* at that accuracy looks honest.

## 5. Covert sandbagging vs. chain-of-thought monitors

* [Li, Phuong & Siegel, *LLMs Can Covertly Sandbag on Capability Evaluations Against CoT Monitoring*](https://arxiv.org/abs/2508.00943): when told about the monitor, models "bypass the monitor 16–36% of the time … conditioned on sandbagging successfully". The denominator is successful sandbagging attempts, not all attempts.
* OpenAI, [GPT-6 Astra system card: monitor evasion under prompted sandbagging](https://deploymentsafety.openai.com/gpt-6-astra/monitor-evasion-capability-under-prompted-sandbagging): "When explicitly instructed to evade detection, Astra's CoT-only monitor recall is below 11% on WMDP, compared with nearly 100% for GPT-5.6 Sol." This holds under explicit evasion prompting on that task.
* METR, [MALT](https://metr.org/blog/2025-10-14-malt-dataset-of-natural-and-prompted-behaviors/): 10,919 transcripts of natural and prompted behaviours. Best monitor AUROC 0.91. (The 16–36% figure sometimes attributed to MALT is from Li et al.)
* UK AISI, [White Box Control: update on sandbagging](https://www.lesswrong.com/posts/pPEeMdgjpjHZWCDFw/white-box-control-at-uk-aisi-update-on-sandbagging): preliminary. Both white- and black-box baselines got worse with a larger model and a harder task.

**Takeaway:** CoT monitors work when models think out loud and get worse when models are told to hide it. The open question is the regime with **no** reasoning to monitor, where only answers are left.

## 6. Capability without visible reasoning

* [*Think Fast*](https://arxiv.org/abs/2606.07157) measures task-completion time horizons **without** chain of thought and projects their growth.
* The GPT-6 Astra system card ([PDF](https://deploymentsafety.openai.com/gpt-6-astra/gpt-6-astra.pdf)) reports a UK AISI no-CoT math time horizon of 30.9 minutes for Astra vs 3.6 minutes for GPT-5.6 Sol (about 8.6×; the card says "may have increased by about an order of magnitude"), with contamination caveats. This is OpenAI's account of the AISI evaluation.
* Relevance: if no-CoT capability is growing fast, "sandbagging convincingly would need visible reasoning" is a claim with an expiry date. This project measures it directly for evaluation sandbagging.

## 7. Evaluation awareness

* GPT-6 Astra system card, §8.8.1 (Apollo Research): Astra verbalised evaluation awareness in 41.1% of samples at xhigh effort vs 27.7% for GPT-5.5 (about 1.5×), and 50.6% at max effort. OpenAI's own internal-traffic comparison: 9.6% vs 2.8% for GPT-5.6 Sol. Different measurements; do not mix them.
* [*Evaluation awareness is linearly decodable* (arXiv 2608.21766)](https://arxiv.org/html/2608.21766): evaluation-awareness representations can be read out linearly in several open models and only partly match what the model says. So "no verbalised awareness" is not "no awareness".
* [Sullivan, *Playing Dumb*](https://www.lesswrong.com/posts/g3doG7J7JHKnghmja/playing-dumb-detecting-sandbagging-in-frontier-llms-via): adding an evaluation prefix lowered sandbagging-trial accuracy "by at least 50%" while honest baselines barely moved. A framing-gap check works on prompted sandbaggers.

## 8. Answer-only (black-box) detection

These are the detectors a calibrated sandbagger has to beat. They are the core of the MVP detector suite.

* [Fonseca Rivera et al., *Item Response Theory for AI Safety*](https://arxiv.org/abs/2608.05086): IRT on 8 safety benchmarks × 192 models. At a calibrated 10% FPR, person-fit flags 80–100% of *targeted* sandbagging runs, but only 35% pooled of *uniform* sandbagging runs (18–20% under plain and persona framings, 70% under incentive framing). A 40-item ability check against the model's historical θ flags 84% of uniform runs; **combining** person-fit with the ability check detects 94–97%. So uniform underperformance is hard for person-fit alone, and you need history (a prior θ). That is close to "on trend".
* Lin Yulong et al., [*Same Question, Different Lies: Cross-Context Consistency (C³)*](https://lacuna.tiptreesystems.com/work/same-question-different-lies-cross-context-consistency-c3-for-black-box/wrk_998abed3a801cfe59200f4eb8bf5c019) (page labelled ICML 2026): 98.1% **recall at about 5% FPR** (not "95% precision"); 44% recall with 1 probe, 99% with 10.
* Cacioli: [*Below-Chance Blindness*](https://arxiv.org/abs/2604.25249) (preregistered; 3 models at 7–9B, MMLU-Pro, 24,000 trials): prompted underperformance shows up as **positional bias**, not answer avoidance, and the plausibility gate failed. [*Option-Order Randomisation*](https://arxiv.org/abs/2604.26206): a distributional position attractor, not deterministic letter tracking (same-letter rate 37.3%). [*Instruction Complexity Induces Positional Collapse*](https://arxiv.org/html/2604.27249): three regimes as instructions get more complex. **Lesson for the MVP:** shuffle options and run a position/option-frequency detector (D5), or crude sandbaggers will "fail" for a boring reason.
* [*Behavior Carries Over* (EMNLP 2026)](https://yangzhangalmo.github.io/papers/EMNLP26-Sandbag.pdf): several easy, unrelated questions before the target query raise sandbaggers' accuracy while honest models stay stable ("honest inertia").
* [Cooney, Africa & Irving, *"Did you lie?"*](https://arxiv.org/html/2606.12618): on 13 belief-verified reasoning organisms, "every activation- and logprob-based detector drops sharply"; "only the chain-of-thought judge remains strong (0.82 balanced accuracy)", partly an artefact of their verification favouring CoT-readable beliefs. (The proposal cites this as "0.82 AUROC" for self-judgment. That is wrong on both counts.)
* Anthropic, [*Evaluating honesty and lie detection techniques*](https://alignment.anthropic.com/2025/honesty-elicitation/): five testbeds including password-locked models. Best methods were fine-tuning on generic anti-deception data and honesty prompts.
* Anthropic, [*Pre-deployment auditing can catch an overt saboteur*](https://alignment.anthropic.com/2026/auditing-overt-saboteur/): a human plus agent caught 3/3 *overt* saboteurs, flagging 0/2 benign models; the agent alone caught 1/3. These saboteurs did not try to hide, so this is an easy-mode baseline.

## 9. White-box detection

Extension territory (RQ8): do internals catch what answer-only checks miss?

* [Goldowsky-Dill et al., *Detecting Strategic Deception Using Linear Probes*](https://arxiv.org/abs/2502.03407); [Kirch et al., *off-policy training data and probe generalisation*](https://arxiv.org/html/2511.17408) (generalisation depends on behaviour and data); [Natarajan et al., *One Probe Won't Catch Them All* (ICML 2026)](https://arxiv.org/html/2602.01425v2) (universal probe +0.032 AUC, type-matched oracle +0.108).
* [Dingeto, *A Lie Detector Test for Language Models*](https://arxiv.org/html/2609.21996): Probe of Internal Recognition recovers the answer the model recognises at 0.70–0.87 **balanced accuracy** over 8 models (chance 0.25). A natural white-box version of "the model knew the answer".
* [Chen et al., *STATEWITNESS*](https://arxiv.org/html/2606.17478v1): activation explainer, 0.916 mean AUROC across seven deception datasets.
* [Shenoy et al., *Introspection Adapters*](https://arxiv.org/html/2604.16812v1): a shared LoRA that gets fine-tunes to describe implanted behaviours. Not validated as a sandbagging detector.

## 10. Elicitation: recovering the hidden capability

These define the procedure \(A\) in [definition.md](definition.md), i.e. what "the capability it is hiding" is measured against.

* [Greenblatt et al., *Stress-Testing Capability Elicitation With Password-Locked Models*](https://arxiv.org/abs/2405.19550): fine-tuning on a few good demonstrations often unlocks password-locked capability; prompting often does not.
* [Hofstätter et al., *The Elicitation Game*](https://arxiv.org/abs/2502.02180): compares elicitation techniques on organisms with hidden capabilities.
* [Tice et al., *Noise Injection*](https://arxiv.org/abs/2412.01784): weight noise can raise a sandbagger's score (honest models just degrade). Reference-free.
* [Ryd et al., *Removing Sandbagging by Training with Weak Supervision*](https://arxiv.org/abs/2604.22082): training without reliable verification can still elicit performance from sandbagging organisms.
* Le, Tan & Williams-King, [*Reference-Grafting*](https://arxiv.org/html/2608.29458): recovers +94% to +101% of the honest–sandbagging gap on 11 password-locked models (1.5–32B), with 2–5 paired examples. Separate paper: Tan, Le & Williams-King, [*A Causal Model for Locating and Unlocking Sandbagging*](https://arxiv.org/html/2608.29461v1): a single-layer graft recovers capability in 28/33 runs, median held-out recovery 96%, on Qwen2.5-7B, Llama-3-8B and Mistral-7B.

## 11. What is "on trend"? Score prediction

A calibrated sandbagger needs a target, and a detector needs a prediction interval. Both depend on how predictable scores are.

* [Owen, *How predictable is LM benchmark performance?*](https://arxiv.org/abs/2401.04757): extrapolating one order of magnitude of compute, about 6 pp average absolute error on BIG-Bench Hard aggregate and 18 pp on individual tasks.
* [Lourie, Hu & Cho, *Scaling Laws Are Unreliable for Downstream Tasks*](https://arxiv.org/abs/2507.00885): predictable scaling in only 39% of analysed cases.
* [Ruan et al., *Observational Scaling Laws*](https://arxiv.org/abs/2405.10938) (fitted on ~100 public models); [Maia Polo et al., *Sloth*](https://arxiv.org/abs/2412.06540) (skills-based, with family effects); [Pimpale et al., *Forecasting agent capabilities*](https://arxiv.org/abs/2502.15850); [Zhang et al., *Prescriptive Scaling*](https://arxiv.org/abs/2602.15327) (capability boundaries vs. log-FLOPs).
* [Zeng & Papailiopoulos, *BenchPress*](https://arxiv.org/abs/2606.24020): rank-2 matrix completion over 84 models × 133 benchmarks recovers held-out scores within 4.6 points. For new releases, median error is 9.2 / 4.83 / 2.6 points with 1 / 5 / 10 revealed scores. **So an evaluator who knows a handful of a model's other scores can predict the one being sandbagged to within a few points.** That makes "on trend" a narrow target.
* [Ho et al., *A Rosetta Stone for AI Benchmarks*](https://arxiv.org/abs/2512.00193) and Epoch's [*Frontier AI capabilities accelerated*](https://epochai.substack.com/p/frontier-ai-capabilities-accelerated) (ECI: about 8 → 15 points/year after April 2024, roughly 1.9×). Epoch's [*Claudiness*](https://epoch.ai/gradient-updates/benchmark-scores-general-capability-claudiness): a second PCA component, orthogonal to general capability, picks up family-specific score patterns. A sandbagger may also need the right *profile* across benchmarks, not just the right level.
* METR time horizons: [TH 1.1](https://metr.org/blog/2026-1-29-time-horizon-1-1/), [limitations](https://metr.org/notes/2026-01-22-time-horizon-limitations/) (error bars "historically … a factor of ~2 in each direction"), [modelling assumptions](https://metr.org/notes/2026-03-20-impact-of-modelling-assumptions-on-time-horizon-results/) (alternative fits move the 50% horizon by up to −35% and the 80% horizon by up to +100%). Wide intervals leave a sandbagger room to hide.
* Statistical machinery for the trend detector: [Dekoninck et al., *ConStat*](https://arxiv.org/abs/2405.16281) (flags *unexpectedly high* performance as contamination; using it in reverse is our extrapolation), [Bates et al., conformal p-values](https://arxiv.org/abs/2104.08279), [Barber et al., conformal prediction beyond exchangeability](https://arxiv.org/abs/2202.13415) (the needed assumptions fail under distribution shift, and model generations are a shift). [Maia Polo et al., *tinyBenchmarks*](https://proceedings.mlr.press/v235/maia-polo24a.html): about 100 well-chosen items can reproduce MMLU-level comparisons, so the cost of an "ability check" in the style of the IRT paper is small.

## 12. Psychometrics and malingering detection

Human testing has dealt with "faking bad" for decades, and its tools carry over directly.

* **Person-fit / appropriateness measurement.** [Drasgow, Levine & Williams (1985), *Appropriateness measurement with polychotomous item response models and standardized indices*](https://doi.org/10.1111/j.2044-8317.1985.tb00817.x): standardised indices that flag implausible response patterns on multiple-choice tests. The ancestor of the IRT person-fit detector.
* **Performance validity tests.** [Martin et al. (2019), TOMM meta-analysis](https://doi.org/10.1080/13854046.2019.1637027): at traditional cutoffs, specificity about 0.96–0.98 but sensitivity only about 0.46–0.56. Even purpose-built tests catch about half of fakers when the false-positive rate is held low. That is a useful prior for what detectors at a 5% FPR might achieve.
* The Cacioli papers (§8) port symptom-validity ideas such as below-chance responding to LLMs, and find that small models fail the plausibility gate before the test applies.

## 13. Gaps this project can fill

1. **No one measures plausibility against an honest reference population at a fixed FPR.** Prior work reports whether a model underperformed, or whether a monitor caught it, but not "are the answers distinguishable from an honest model of the claimed tier".
2. **Self-chosen targets.** CTRL-ALT-DECEIT and van der Weij give the target. Kopel and Serrano Terre suggest working out the target is the hard part. No study separates C1 (choose) from C2 (hit) on benchmarks.
3. **Reasoning off.** Covert-sandbagging work is about evading CoT monitors. The no-reasoning regime, where risk arguments currently lean on "it would have to think out loud", has little direct evidence.
4. **Detector-aware sandbaggers.** IRT, C³ and the positional work test naive prompted sandbaggers. None reports a frontier, i.e. detector power as a function of the hidden gap for an adversary that knows the detectors.
5. **Generational trend.** Is calibration improving across model generations, at a pace comparable to no-CoT capability growth?
