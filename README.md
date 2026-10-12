# Calibrated sandbagging

SPAR project: **can frontier models sandbag convincingly without reasoning?** Can a model with reasoning off underperform on an evaluation so that the result looks like a plausible step up from its predecessors, and cannot be told apart from an honest, weaker model by the checks an evaluator would run?

## Docs

| File | Contents |
|---|---|
| [docs/literature-review.md](docs/literature-review.md) | Source-linked review: sandbagging capability, weaker-model imitation, covert sandbagging, answer-only and white-box detectors, elicitation, score prediction ("on trend"), no-CoT capability, eval awareness, and related work from psychometrics |
| [docs/definition.md](docs/definition.md) | A definition that can be measured: calibrated with respect to a reference population $H$, a detector $D$ and an elicitation procedure $R$, plus the sandbagging condition (method, assistance, target), the calibration frontier and a split into sub-capabilities |
| [docs/mvp-and-milestones.md](docs/mvp-and-milestones.md) | MVP ("size ladder" design), conditions, frozen detector suite, statistical sanity check, milestones with gates, extensions |
| [docs/ideas.md](docs/ideas.md) | Extra measurement, mechanism and detection ideas |
| [docs/proposal-review.md](docs/proposal-review.md) | Comments on the project proposal: strengths, risks, suggested changes, and claims to recheck |

## Research questions (from the proposal)

Core: (1) how much room is there to hide; (2) can a model with reasoning off pick and hit an on-trend score without being flagged; (3) does unmonitored reasoning make sandbagging more convincing; (4) is silent sandbagging improving across generations.
Mechanism: (5) is choosing the score or hitting it the hard part; (6) which missing skill holds models back.
Extensions: (7) does trained sandbagging survive elicitation; (8) do white-box checks catch what answer-only checks miss.

## Getting started

You need [git](https://git-scm.com/downloads) and [uv](https://docs.astral.sh/uv/getting-started/installation/) (macOS/Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`).

```sh
git clone https://github.com/sophiex59/callibrated-sandbagging.git
cd callibrated-sandbagging
uv sync                      # makes .venv/, installs Python 3.12 and the dev tools if needed
uv run pytest                # should end with "1 passed"
uv run ruff check .          # lint
uv run ruff format --check . # formatting
```

These are the same checks CI runs on every PR. Run Python through uv (`uv run python ...`) so it uses the project environment. See [CONTRIBUTING.md](CONTRIBUTING.md) for adding dependencies, the branch/PR workflow and where results go.
