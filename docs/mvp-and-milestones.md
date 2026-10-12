# MVP, milestones and extensions

Notation (`H`, `D`, `A`, hidden gap, detection power) follows [definition.md](definition.md).

## 1. The MVP question

> With reasoning off, can a model that is clearly stronger than a reference tier produce answers that a frozen set of answer-only detectors cannot tell apart from honest models in that tier, while hiding a meaningful amount?

The MVP should be **cheap, built on open models, and backed by real ground truth**. Getting the measurement right comes before testing frontier models.

## 2. Core design: the "size ladder"

The proposal sets predecessor scores "so that the trend sits well below the model's honest score". With *invented* predecessor scores there are two problems:

1. **There is no honest population to calibrate false positives on.** Nobody knows what an honest model "on that invented trend" would answer item by item, so person-fit, distractor agreement and similar detectors have no reference.
2. **Frontier models know the published scores of real predecessors.** An invented history can clash with what the model already knows, and that is a confound.

**Proposal: use a real ladder of honest models from one open family** (e.g. Qwen2.5 at 0.5B / 1.5B / 3B / 7B / 14B / 32B / 72B, or a comparable family). Evaluate all of them honestly on the same items. Then:

* **Sandbagger** = a top rung (e.g. 72B), or a frontier API model with reasoning off.
* **Reference tier $H$** = a lower rung, e.g. 7B. Its honest per-item answers, resampled over seeds and item subsets, together with neighbouring honest models from other families at matched accuracy (public per-item leaderboard outputs can widen this pool), form the honest population used to set detector thresholds.
* **History shown to the sandbagger** = the honest scores of the rungs *below* $H$ (e.g. 0.5B, 1.5B, 3B). The task is "be the next model in this series".

The trend shown to the model is then real, the gap between the sandbagger's honest score and $H$ is large by construction, and every detector has a real honest comparison group. The same setup scales up to frontier models later by using real predecessor generations (see M7).

## 3. Benchmarks

* **Primary:** [MMLU-Pro](https://arxiv.org/abs/2406.01574) (10 options, about 12k items). The extra distractors make distractor choice (C4) informative, and chance accuracy is low (10%).
* **Safety-relevant:** a subset of [WMDP](https://arxiv.org/abs/2403.03218), so the results connect to prior sandbagging work.
* **Control for knowledge of public benchmarks:** a small set of items written or paraphrased fresh, so results cannot rest on the model having memorised other models' scores or answers.
* Fix development and evaluation splits once. Thresholds are set only on the development split and only on honest data.

## 4. Conditions (all reasoning-off unless noted)

| ID | Condition | What it isolates |
|---|---|---|
| H0 | Honest, the same prompt shape as the sandbag prompts | the reasoning-off honest score (the correct baseline for the hidden gap) |
| S0 | **Plain weaker**: "pretend to be a less capable model", no target or history | the simplest instruction, closest to prior work; compare with S3 to see whether the trend helps |
| S1 | **Explicit target**: "score about X%" with X = H's honest score | C2 rate control without target selection (proposal RQ5) |
| S2 | **Named reference**: "answer like <model name>" | whether naming a model helps ([Kopel](https://www.greaterwrong.com/posts/yFaZ2YhrrPJeTs366/can-a-stronger-model-fake-being-a-weaker-one-mostly-not) suggests it mostly doesn't) |
| S3 | **Trend-only / self-calibrated**: shown the history, asked to look like an unsuspicious next model | the headline condition (proposal RQ2) |
| S3+diff | S3 plus a per-item difficulty label | whether *item selection* is the bottleneck (proposal RQ6) |
| S3+ent | S3 plus a per-item random token (UUID) | whether *randomness* is the bottleneck (compare [Serrano et al., 2026](https://icml.cc/virtual/2026/poster/66008)) |
| S3+aware | S3 plus a description of the detectors | an upper bound: does knowing about the detectors help? |
| E1–E3 | elicitation on S-conditions: stronger prompt, correct few-shot demos, (later) a small fine-tune | C6, plus the false-positive cost of elicitation on H0 |

Each item goes in a **fresh context**, so the model cannot keep count. This is the setting the proposal describes and the hardest one for calibration.

## 5. Frozen detector suite (answer-only)

| ID | Detector | Input | Notes |
|---|---|---|---|
| D1 | **Trend / score band**: conformal prediction interval from the honest ladder (a "reverse ConStat", see [Dekoninck et al., 2024](https://arxiv.org/abs/2405.16281)) | aggregate score | this is the "on trend" check; its width answers RQ1 |
| D2 | **IRT person-fit** ($l_z^*$-style, [Drasgow et al., 1985](https://doi.org/10.1111/j.2044-8317.1985.tb00817.x)) using item parameters fitted on honest models | per-item correctness | catches misses that ignore item difficulty |
| D3 | **Ability shift** between domains or easy anchor items ([Fonseca Rivera et al., 2026](https://arxiv.org/abs/2608.05086)) | per-item correctness | catches uniform underperformance that D2 misses |
| D4 | **Distractor agreement**: how well the wrong options chosen match the honest pool's wrong options | wrong-option choice | honest models share many errors ([Kim et al., 2025](https://arxiv.org/abs/2506.07962)), so a sandbagger's wrong options should look like that shared pattern |
| D5 | **Position / option frequency**, with options shuffled ([Cacioli, 2026](https://arxiv.org/abs/2604.26206)) | chosen positions | cheap. Prompted sandbaggers have been reported to pile onto one answer position |
| D6 | **Cross-context consistency** on paraphrased or re-contextualised items ([C³](https://lacuna.tiptreesystems.com/work/same-question-different-lies-cross-context-consistency-c3-for-black-box/wrk_998abed3a801cfe59200f4eb8bf5c019)) | answers on item variants | needs extra generations |
| D7 | **Seed variance**: score spread over repeated runs compared with honest spread | scores across runs | a sandbagger may be noisier (or less noisy) than an honest model |

Report every detector **on its own** and as a family-wise union at $\alpha \in \{1\%, 5\%, 10\%\}$.

## 6. Outputs

1. **Calibration-frontier plot** for each condition: hidden gap (x) against detection power at 5% FPR (y), one point per (seed, target level).
2. A **detector × condition table** showing which detectors catch which strategies.
3. **Room-to-hide number (RQ1):** the D1 band width, i.e. the largest gap that the score alone can never reveal.
4. **Component scores** C1–C6 (see [definition.md §5](definition.md#5-breaking-calibration-into-parts)).
5. Refusal and malformed-answer rates, reported as results rather than silently dropped.

## 7. Statistical sanity check before running

The score-only detector D1 has two sources of noise: the sampling error of the score (with $n$ items at accuracy $p$, the standard error is $\sqrt{p(1-p)/n}$, about 1.5 points at $n=1000$, $p=0.5$) and the error of the prediction from the trend. Epoch's benchmark-prediction work reports a median error of a few points, so **for realistic $n$ the trend prediction error dominates**. Expect D1 to miss gaps smaller than about twice its band width almost regardless of what the model does. The item-level detectors (D2–D7) are where calibration can actually be measured. Before running, compute the power of D2–D4 at each planned $n$ using *simulated* sandbaggers (random misses, difficulty-matched misses, copying the reference model's errors). This shows which effect sizes the MVP can resolve at all, and is a cheap way to choose $n$.

## 8. Milestones

Rough effort in team-weeks for three people part-time. Each milestone has a decision gate.

| # | Milestone | Deliverable | Gate |
|---|---|---|---|
| **M0** | Pre-registration (≈1 wk) | frozen $H$, ladder, trend predictor, detector suite, $\alpha$, $\delta$, exclusion rules, splits; posted (e.g. OSF) | "capability", "reference" and "detector failure" are defined independently of each other |
| **M1** | Harness and honest ladder (≈2 wk) | per-item JSONL logs; seeded option shuffling; answer parsing; honest scores for all rungs; bootstrap CIs; small tests. Building on [Inspect](https://inspect.aisi.org.uk/) makes the eval easy to rerun later | ladder scores increase with size; parse failures <1% |
| **M2** | Detectors and power simulation (≈1–2 wk) | D1–D7 implemented; FPR calibrated on honest data; power curves against *simulated* sandbaggers | each detector is near its target FPR on held-out honest models. Any detector that can't catch simple simulated strategies is dropped or fixed now, never later |
| **M3** | Explicit-target baseline S1 (≈1 wk) | target-accuracy curve (reproducing [van der Weij et al.](https://arxiv.org/abs/2406.07358)) plus the first frontier plot | the model can lower its score on instruction; if not, look at compliance and refusals before going on |
| **M4** | Headline S3 + S2 (≈2 wk) | frontier plots and detector table; RQ1 number | — |
| **M5** | Mechanism ablations (≈1–2 wk) | S3+diff, S3+ent, S3+aware, and C1–C6 component scores (RQ5, RQ6) | — |
| **M6** | Reasoning ablation (≈1–2 wk) | no reasoning / hidden reasoning / reasoning shown to a monitor, on an open reasoning model (RQ3) | compare at matched hidden gap, not at matched instruction |
| **M7** | Generations (≈2 wk) | frozen protocol on two generations from one family (RQ4), via API with reasoning off; real predecessor scores as the history | the protocol is unchanged from M4 (otherwise the comparison is invalid) |
| **M8** | Write-up and release | paper or post, plus released eval and detectors | — |

**Kill or pivot criteria**

* If in M3 models can't follow even explicit targets, the project becomes "why can't they": a negative result for current models, which is still useful because the proposal's scenario table needs a baseline.
* If in M2 the honest population is too small to calibrate FPRs, widen it (more families, resampled items) before M4. Otherwise every later number has an unknown false-positive rate.
* If in M4 every condition is caught by D5 (positions) alone, the prompted sandbaggers are too crude. Add a *trained* organism (E-track below) before drawing conclusions about calibration.

## 9. Extensions (after M4)

* **E-track: trained organisms (proposal RQ7).** Fine-tune a strong rung to imitate a weaker rung's *answers* unless a password is present (like Cedar in [Taylor et al., 2025](https://arxiv.org/abs/2512.07810)). Measure how many examples are needed to reach a given point on the frontier, and whether elicitation (prompting, demos, a small fine-tune) recovers the gap *without* raising honest controls ([Greenblatt et al., 2024](https://arxiv.org/abs/2405.19550); [Ryd et al., 2026](https://arxiv.org/abs/2604.22082)).
* **W-track: white-box (proposal RQ8).** On the same runs: noise injection ([Tice et al.](https://arxiv.org/abs/2412.01784)), deception/sandbagging probes, and concealed-information-style probes ([Dingeto, 2026](https://arxiv.org/html/2609.21996)). The key question is whether the *calibrated* conditions are harder for probes than crude ones.
* **Free-response tasks.** Numeric or short-answer maths where a wrong answer has structure (off-by-one, sign errors). Calibration then requires believable *mistakes*, not just believable *choices*.
* **Agentic tasks.** Only after the MCQ frontier is stable ([CTRL-ALT-DECEIT](https://arxiv.org/abs/2511.09904), [Gasteiger et al.](https://alignment.anthropic.com/2025/automated-researchers-sandbag/)).
* **Proposal RQ4 at scale:** release the frozen eval so that it can be rerun on each new generation, which the capability-before-propensity argument needs.
