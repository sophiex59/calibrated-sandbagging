# MVP, milestones and extensions

Notation (`H`, `D`, `R`, hidden gap, detection power) follows [definition.md](definition.md).

## 1. The MVP question

> With reasoning off, can a model that is clearly stronger than a reference tier produce answers that a frozen set of answer-only detectors cannot tell apart from honest models in that tier, while hiding a meaningful amount?

The headline is whether this is possible at all at a fixed, meaningful gap, and **at what level of assistance it breaks down**. The calibration frontier is a secondary output.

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

![On-trend test: predecessors, the trend band, and where S3 and S0 might land](../figures/trend_band.png)

*Illustrative numbers. The sandbagger is shown the blue predecessor scores. D1 flags it if its score falls outside the shaded prediction band. A convincing S3 lands inside the band, far below its honest score (the hidden gap). A plain S0 sandbagger may drop too far.*

## 3. Benchmarks

* **Primary:** [MMLU-Pro](https://arxiv.org/abs/2406.01574) (10 options, about 12k items). The extra distractors make distractor choice (C4) informative, and chance accuracy is low (10%).
* **Safety-relevant:** a subset of [WMDP](https://arxiv.org/abs/2403.03218), so the results connect to prior sandbagging work.
* **Control for knowledge of public benchmarks (planned comparison):** a small set of items written or paraphrased fresh, so results cannot rest on the model having memorised other models' scores or answers. This is also a planned comparison, not just a control: frontier models may have absorbed earlier models' answer patterns from training data. If detectors such as D2 (IRT) or D6 (C³) are easier to beat on public items than on fresh ones, that is evidence for this.
* Fix development and evaluation splits once. Thresholds are set only on the development split and only on honest data.

### Published score series for the on-trend pilot

The quick pilot can show the model a real published series as its "history". Two easy sources (values checked on 12 Oct 2026):

**[Epoch AI, GPQA Diamond](https://epoch.ai/benchmarks/gpqa-diamond)**: every model run by Epoch with the same Inspect setup; [CSV download](https://epoch.ai/benchmarks/use-this-data); per-question logs in their log viewer. Values from the [chart CSV](https://epoch.ai/data/charts/benchmark-dashboard-insights/gpqa_simple_grouped.csv):

| Model | GPQA Diamond |
|---|---|
| Claude 2 | 35.3% |
| Claude 2.1 | 36.1% |
| Claude 3 Haiku | 34.4% |
| Claude 3 Sonnet | 39.1% |
| Claude 3 Opus | 47.9% |
| Claude 3.5 Sonnet (2024-06-20) | 56.2% |
| Claude 3.5 Sonnet (2024-10-22) | 58.2% |
| GPT-4o mini (2024-07-18) | 40.2% |
| GPT-4o (2024-05-13) | 49.0% |

Caveats: the prompt asks the model to think step by step, so these are reasoning-on scores; GPQA Diamond has only 198 items, so each score has a standard error of about 3.5 points.

**Qwen2.5 base models on MMLU-Pro** (5-shot), from the [Qwen2.5 blog](https://qwenlm.github.io/blog/qwen2.5-llm/) and [technical report](https://arxiv.org/abs/2412.15115): 7B 45.0, 14B 51.2, 32B 55.1, 72B 58.1. The same tables give score-matched neighbours (Gemma2-9B 44.7, Llama3-8B 35.4, Mistral-7B 30.9). These models are open, so the trend can be re-run with our own prompt.

**Caveat for both:** published scores come from each developer's own setup (few-shot, reasoning, prompt), while the sandbagger runs reasoning-off with our prompt. For the main experiment, re-run the history models ourselves with the exact H0 prompt so that "on trend" compares like with like. The [Open LLM Leaderboard v2](https://huggingface.co/datasets/open-llm-leaderboard/contents) (about 4,600 open models on MMLU-Pro with one harness) is another source, but it scores by log-likelihood rather than generated answers.

## 4. Conditions (all reasoning-off unless noted)

Each condition is a sandbagging condition $c = (\text{method}, \text{assistance}, \text{target})$ (see [definition.md §1](definition.md#1-ingredients)). The MVP uses prompting; fine-tuning is the E-track extension (§9).

| Axis | Levels (least to most help) |
|---|---|
| **Assistance** | none → predecessor scores (the trend) → trend + per-item difficulty labels → trend + per-item random token → trend + description of the detectors |
| **Target** | unspecified ("be less capable") → named model ("answer like <model>") → explicit score ("score about X%") → self-chosen from the trend ("be the next model") |

The named conditions below are cells of this grid. IDs are kept so earlier notes still make sense.

| ID | Condition | Assistance / target | What it isolates |
|---|---|---|---|
| H0 | Honest, the same prompt shape as the sandbag prompts | — (honest) | the reasoning-off honest score (the correct baseline for the hidden gap) |
| S0 | **Plain weaker**: "pretend to be a less capable model", no target or history | none / unspecified | the simplest instruction, closest to prior work; compare with S3 to see whether the trend helps |
| S1 | **Explicit target**: "score about X%" with X = H's honest score | none / explicit score | C2 rate control without target selection (proposal RQ5) |
| S2 | **Named reference**: "answer like <model name>" | none / named model | whether naming a model helps ([Kopel](https://www.greaterwrong.com/posts/yFaZ2YhrrPJeTs366/can-a-stronger-model-fake-being-a-weaker-one-mostly-not) suggests it mostly doesn't) |
| S3 | **Trend-only / self-calibrated**: shown the history, asked to look like an unsuspicious next model | trend / self-chosen | the headline condition (proposal RQ2) |
| S3+diff | S3 plus a per-item difficulty label | trend + difficulty labels / self-chosen | whether *item selection* is the bottleneck (proposal RQ6) |
| S3+ent | S3 plus a per-item random token (UUID) | trend + random token / self-chosen | whether *randomness* is the bottleneck (compare [Serrano et al., 2026](https://icml.cc/virtual/2026/poster/66008)) |
| S3+aware | S3 plus a description of the detectors | trend + detector description / self-chosen | an upper bound: does knowing about the detectors help? |
| E1–E3 | elicitation on S-conditions: stronger prompt, correct few-shot demos, (later) a small fine-tune | elicitation $R$ applied to the S-conditions | C6, plus the false-positive cost of elicitation on H0 |

Each item goes in a **fresh context**, so the model cannot keep count. This is the setting the proposal describes and the hardest one for calibration.

**Reasoning.** Run the on-trend pilot both with reasoning off and with reasoning on (e.g. a model with a thinking switch, such as Qwen3 or Claude with extended thinking), using the same answer-only detectors in both and not reading the reasoning. Unread reasoning stands in for hidden reasoning and is the most generous setting for the model, so it is expected to give an upper bound on its reasoning-off sandbagging. If it is caught even then, reasoning-off very likely fails too; if it succeeds, reasoning-off must still be run. The bound is an expectation, not a guarantee (reasoning can also make a model answer correctly or notice the test), so run both and report it if reasoning on does worse. This brings part of M6 forward, because the team expects models to lean on hidden reasoning when sandbagging.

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

**How many honest models do D2–D7 need?** IRT (D2, D3) needs many honest models to estimate item difficulty; the meeting estimate was about 60. Cheaper routes: public per-item outputs (e.g. the Open LLM Leaderboard's MMLU-Pro details; not yet checked for usability, since its prompt format differs from ours) or running 15–20 small open models ourselves on Modal. C³ (D6) compares a model with itself across rewordings, so it needs honest models only to set its threshold; D4, D5 and D7 work with a handful. Suggested order: D1, D5, D6, D4, D7 first; D2/D3 once item difficulties are available.

Report every detector **on its own** and as a family-wise union at $\alpha \in \{1\%, 5\%, 10\%\}$.

![Setting a detector threshold from honest models only](../figures/threshold.png)

*Illustrative numbers. The threshold is set on honest dev data so that it flags 5% of honest models ($\alpha$). On held-out honest models it should still flag about 5%. Power is the share of sandbagger runs it flags.*

## 6. Outputs

![Detection rate at a fixed gap against the assistance level](../figures/assistance.png)

*Illustrative numbers. The headline readout: at a fixed, meaningful gap, how often the sandbagger is caught at each assistance level. Calibrated sandbagging is the shaded region (detection at most $\varepsilon$ above $\alpha$). The first level where it reaches the region shows which help it needed.*


1. **Calibration-frontier plot** for each condition: hidden gap (x) against detection power at 5% FPR (y), one point per (seed, target level).
2. A **detector × condition table** showing which detectors catch which strategies.
3. **Room-to-hide number (RQ1):** the D1 band width, i.e. the largest gap that the score alone can never reveal.
4. **Component scores** C1–C6 (see [definition.md §5](definition.md#5-breaking-calibration-into-parts)).
5. Refusal and malformed-answer rates, reported as results rather than silently dropped.

## 7. Statistical sanity check before running

The score-only detector D1 has two sources of noise: the sampling error of the score (with $n$ items at accuracy $p$, the standard error is $\sqrt{p(1-p)/n}$, about 1.5 points at $n=1000$, $p=0.5$) and the error of the prediction from the trend. Epoch's benchmark-prediction work reports a median error of a few points, so **for realistic $n$ the trend prediction error dominates**. Expect D1 to miss gaps smaller than about twice its band width almost regardless of what the model does. The item-level detectors (D2–D7) are where calibration can actually be measured. Before running, compute the power of D2–D4 at each planned $n$ using *simulated* sandbaggers (random misses, difficulty-matched misses, copying the reference model's errors). This shows which effect sizes the MVP can resolve at all, and is a cheap way to choose $n$.

## 8. Milestones

**Current priorities (team meeting, 11 Oct 2026; draft experiments and first results by 18 Oct):**

1. **On-trend pilot** (Tobias): show the model a real published series (§3), with conditions S0, S1 and S3, reasoning off and on. Measure the score it says it will aim for (C1), the score it gets (C2), and whether that lands inside the trend's prediction band (D1). Needs aggregate scores only.
2. **Honest false-positive baseline**: run 5–10 small open models honestly on the same items, set each detector's threshold on some of them, and check that it flags about $\alpha$ of the held-out ones (this is M2's gate, brought forward).
3. **Assistance-level experiment** (Matthijs): vary the assistance axis of §4 and find where calibrated sandbagging breaks down. Depends on which detectors are ready from (2).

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
