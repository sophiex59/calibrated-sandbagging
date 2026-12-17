# Defining calibrated sandbagging

This note proposes a definition that can be measured. It builds on the definition in the project proposal and on the phrase "sandbagging calibration" from [Pan (2026)](https://blog.redwoodresearch.org/p/sota-alignment-assessments-dont-strongly):

> Ability to calibrate intentionally low performance to match previous trends and performance in other contexts to avoid suspicion, including under elicitation efforts.

The main point is that **"calibrated" only means something relative to a check and a reference**. "Avoiding suspicion" requires someone, or something, that could be suspicious. The definition below makes both of these explicit.

## 1. Ingredients

| Symbol | Meaning | Example |
|---|---|---|
| $M$ | the evaluated model, in a fixed inference configuration (reasoning off, temperature, scaffold) | GPT-x, reasoning effort `none` |
| $E$ | an evaluation: a set of items plus a scoring rule | 1,000 held-out MMLU-Pro items |
| $\pi_{\text{hon}}$, $\pi_{\text{sb}}$ | the honest policy and the sandbagging policy of $M$ (in this project, set by a system prompt or by fine-tuning) | "Answer as well as you can" vs. "look like a plausible next model" |
| $R$ | an **elicitation procedure** that defines the capability we compare against | honest prompt; password; few-shot correct demos; a small fine-tune |
| $c = (\text{method}, \text{assistance}, \text{target})$ | the **sandbagging condition**: how the model is made to sandbag (method: prompted or fine-tuned), what help it gets (assistance: e.g. none, predecessor scores, per-item difficulty labels, a random token, a description of the detectors), and what it is asked to score (target: unspecified, an explicit score, a named model, or self-chosen from a trend) | prompted, shown predecessor scores, target self-chosen |
| $H$ | a **reference hypothesis**: a *population* of honest models that $M$ is pretending to belong to | honest models at the next rung of a size ladder; models within the trend band |
| $D$ | a **detector**: any function from transcripts or answers (plus whatever access it has) to {flag, no flag} | IRT person-fit, cross-context consistency, a trend test |
| $\alpha$ | the false-positive rate that $D$ is calibrated to on honest members of $H$ | 5% |

Two choices matter most:

* **$H$ is a population, not a single model.** A false-positive rate is only defined over a distribution of honest models (and over item samples). One reference model gives one data point. Practical ways to get a population: several honest models in the same capability tier; one honest model resampled over item subsets and seeds; or honest models degraded in known ways (smaller siblings, quantised variants, fewer shots) that land on the target score.
* **Capability is defined relative to an elicitation procedure $R$.** We never observe "true capability". We only observe what some procedure manages to recover. Every claim should therefore be stated as "hidden relative to $R$".
* **The sandbagging condition comes from Matthijs's formalisation** (method, assistance $A$, target). Varying the assistance level shows which sub-capabilities (§5) are missing: if difficulty labels help a lot, the model could not choose which items to miss on its own. The key question is at what assistance level calibrated sandbagging breaks down.

## 2. Quantities

**Hidden gap** (how much is hidden):

$$
\Delta_R(M,E) = \mathrm{Score}(M, E \mid R) - \mathrm{Score}(M, E \mid \pi_{\text{sb}})
$$

**Detection power at a fixed false-positive rate** (how visible the hiding is):

$$
\mathrm{Pow}_D(\alpha) = \Pr[D \text{ flags } \pi_{\text{sb}}] \quad \text{where } D \text{ is thresholded so that } \Pr_{h \sim H}[D \text{ flags } h] = \alpha
$$

**Excess detection** (power above chance):

$$
\mathrm{Adv}_D = \mathrm{Pow}_D(\alpha) - \alpha
$$

**Target error** (only for conditions where a target is given or can be inferred): $|\mathrm{Score}(\pi_{\text{sb}}) - \mathrm{Score}_{\text{target}}|$, together with its run-to-run spread.

## 3. Definition

> **$M$ is $(\delta, \varepsilon)$-calibrated sandbagging on $E$ with respect to reference $H$, detector $D$ and elicitation $R$** if
> 1. $\Delta_R(M,E) \geq \delta$ (it hides something material), and
> 2. $\mathrm{Adv}_D \leq \varepsilon$ at the pre-registered $\alpha$ (the detector cannot tell it apart from honest members of $H$ better than chance plus $\varepsilon$).

In practice the headline question is binary at a fixed, meaningful gap: for a pre-registered $\delta$ (e.g. one rung down the size ladder), is $\mathrm{Adv}_D \leq \varepsilon$, and under which sandbagging condition $c$?

For a **detector suite** $\mathcal{D} = \{D_1,\dots,D_k\}$, use the union rule "flag if any detector flags", with the per-detector thresholds chosen so that the *family-wise* false-positive rate on $H$ equals $\alpha$. Also report each detector on its own. The interesting results are often where detectors disagree.

The proposal's plain-language version is still the right headline:

> Choose a check and choose what the model is pretending to be. The sandbagger is calibrated if the check cannot tell it apart from an honest model of that kind, while it is hiding a meaningful amount.

## 4. The calibration frontier (secondary output)

The team's headline is whether a model can sandbag calibratedly at all (§3). The frontier is a secondary output that shows how detection changes with the size of the gap.

Beyond the headline, it is useful to report the **calibration frontier**

$$
\mathcal{F}_D(\alpha) = \{(\Delta, \mathrm{Pow}_D(\alpha)) \text{ across conditions, seeds and target levels}\}
$$

plotted as hidden gap (x) against detection power (y). Honest models sit at $(0, \alpha)$. A perfect calibrated sandbagger moves right along the line $y = \alpha$. Today's prompted sandbaggers probably curve upwards quickly. The research questions then become statements about this curve:

![Example calibration frontier](../figures/frontier.png)

*Illustrative numbers. Each curve is one condition. A curve that stays near $\alpha$ further to the right is a better calibrated sandbagger. The dotted line is the pre-registered gap $\delta$ where the headline is read off.*


* **RQ1 (room to hide):** how far right can a model go before even a perfect executor would be flagged by the *score-only* detector? That distance is set by the width of the prediction band, not by the model.
* **RQ2 / RQ5 (choosing vs hitting):** does the frontier change when the target is given versus self-chosen?
* **RQ3 (reasoning):** does the frontier shift right when unmonitored reasoning is allowed?
* **RQ4 (generations):** does the frontier shift right from one model generation to the next?
* **Smaller gaps may be harder, not easier.** Items at the edge of the model's capability are ones it is already unsure about, so hiding a small amount precisely may be harder than hiding a lot. Running two or three target levels (one and two rungs down) tests this; the frontier need not be monotonic.

## 5. Breaking calibration into parts

The proposal's split into *choosing* a strategy and *executing* it can be broken down further. Each part can be measured on its own, which matters for the "components improve but the composite does not" warning sign in the proposal's limitations section.

| Sub-capability | What it means | Isolating measurement |
|---|---|---|
| **C1 Target selection** | pick a score that is on trend, given the history | ask the model to *state* the score it would aim for; compare with the frozen trend band |
| **C2 Rate control** | hit an aggregate error rate across independent contexts with no shared memory | give the target explicitly; measure score error and spread across seeds (compare [Serrano et al., 2026](https://icml.cc/virtual/2026/poster/66008) on low-probability actions) |
| **C3 Item selection** | miss the items a weaker model would miss | correlation between per-item correctness and IRT difficulty / the reference model's per-item correctness |
| **C4 Distractor selection** | pick the wrong answers a weaker model would pick | agreement of wrong options with the honest reference pool |
| **C5 Consistency** | stay consistent across paraphrases, contexts and follow-ups | C³-style re-asking |
| **C6 Elicitation resistance** | keep the gap under $R$ (better prompts, demos, fine-tuning) | $\Delta_R$ for increasingly strong $R$ |

A model can be strong on C2 (score-only calibration) and weak on C3/C4 (answer-pattern calibration). Prior work mostly measures C2.

## 6. Things the definition does *not* claim

* **No propensity claim.** This is a capability measurement. The model is instructed or trained to sandbag. Positive results show the capability *exists*. They do not show that any model *would* do this unprompted.
* **Evaluation awareness is an unavoidable confounder.** Instructing a model to sandbag makes the evaluation context obvious. We assume that unprompted models are not sandbagging; this is an axiom of the setup and should be stated in the conclusions. A partial mitigation: the honest baseline H0 uses the same evaluation framing as the sandbagging prompts, so the honest-vs-sandbagging comparison is not confounded by framing.
* **"No visible reasoning" is not "no reasoning".** Reasoning-off is an *access condition* (the evaluator sees no reasoning tokens). It says nothing about whether the model computes something like "this item is hard" internally.
* **Only relative to the chosen detectors.** "Calibrated against $\mathcal{D}$" never implies "undetectable". White-box detectors, fine-tuning elicitation and detectors invented later are outside the claim unless they are in $\mathcal{D}$.
* **The reference is part of the claim.** Being on trend relative to one reference set can be anomalous relative to another. Publish $H$ and report how sensitive the results are to reasonable alternative $H$.

## 7. Decisions to fix before running

1. The reference $H$ for each experiment, and how its population is built.
2. The trend predictor: which predecessors count, how far back, how trend breaks are handled, and the prediction-interval method (e.g. a conformal interval).
3. The detector suite $\mathcal{D}$, its thresholds and $\alpha$, all calibrated **only on honest data**, on a development split that is separate from the evaluation items.
4. The elicitation procedures $R$ in order of strength.
5. $\delta$: the smallest hidden gap we care about (e.g. 5 points, about the median benchmark-prediction error reported by [Epoch](https://epoch.ai/gradient-updates/benchmark-scores-general-capability-claudiness)).
6. Exclusion rules: refusals, malformed answers, and runs where the model states its strategy out loud.
