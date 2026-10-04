# Calibrated sandbagging

SPAR project: **can frontier models sandbag convincingly without reasoning?** That is, can a model with reasoning off underperform on an evaluation so that the result looks like a plausible step up from its predecessors, and cannot be told apart from an honest, weaker model by the checks an evaluator would run?

## Docs

| File | Contents |
|---|---|
| [docs/literature-review.md](docs/literature-review.md) | Source-linked review: sandbagging capability, weaker-model imitation, covert sandbagging, answer-only and white-box detectors, elicitation, score prediction ("on trend"), no-CoT capability, eval awareness, and related work from psychometrics |
| [docs/definition.md](docs/definition.md) | A definition that can be measured: calibrated with respect to a reference population $H$, a detector $D$ and an elicitation procedure $A$, plus the calibration frontier and a split into sub-capabilities |
| [docs/mvp-and-milestones.md](docs/mvp-and-milestones.md) | MVP ("size ladder" design), conditions, frozen detector suite, statistical sanity check, milestones with gates, extensions |
| [docs/ideas.md](docs/ideas.md) | Extra measurement, mechanism and detection ideas |
| [docs/proposal-review.md](docs/proposal-review.md) | Comments on the project proposal: strengths, risks, suggested changes, and claims to recheck |

## Research questions (from the proposal)

Core: (1) how much room is there to hide; (2) can a model with reasoning off pick and hit an on-trend score without being flagged; (3) does unmonitored reasoning make sandbagging more convincing; (4) is silent sandbagging improving across generations.
Mechanism: (5) is choosing the score or hitting it the hard part; (6) which missing skill holds models back.
Extensions: (7) does trained sandbagging survive elicitation; (8) do white-box checks catch what answer-only checks miss.
