# Calibrated sandbagging

SPAR project: **can frontier models sandbag convincingly without reasoning?** Can a model with reasoning off underperform on an evaluation so that the result looks like a plausible step up from its predecessors, and cannot be told apart from an honest, weaker model by the checks an evaluator would run?


## Research questions (from the proposal)

Core: (1) how much room is there to hide; (2) can a model with reasoning off pick and hit an on-trend score without being flagged; (3) does unmonitored reasoning make sandbagging more convincing; (4) is silent sandbagging improving across generations.
Mechanism: (5) is choosing the score or hitting it the hard part; (6) which missing skill holds models back.
Extensions: (7) does trained sandbagging survive elicitation; (8) do white-box checks catch what answer-only checks miss.

## Notes so far

- [docs/methods.md](docs/methods.md): how we have tried to elicit sandbagging (prompt families, probe A) and what happened.
- [docs/experiment-log.md](docs/experiment-log.md): dated runs so far, including their outcomes and log locations.
- [docs/data.md](docs/data.md): where experiment logs and results are stored (Modal volume, private HF dataset).
- [docs/detectors.md](docs/detectors.md): the detectors tried (answer-only, text-based, trend-based), with worked examples and limits.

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
