# Calibrated sandbagging

SPAR project: **can frontier models sandbag convincingly without reasoning?** Can a model with reasoning off underperform on an evaluation so that the result looks like a plausible step up from its predecessors, and cannot be told apart from an honest, weaker model by the checks an evaluator would run?

## Docs

| File | Contents |
|---|---|
| [docs/literature-review.md](docs/literature-review.md) | Source-linked review: sandbagging capability, weaker-model imitation, covert sandbagging, answer-only and white-box detectors, elicitation, score prediction ("on trend"), no-CoT capability, eval awareness, and related work from psychometrics |
| [docs/definition.md](docs/definition.md) | A definition that can be measured: calibrated with respect to a reference population $H$, a detector $D$ and an elicitation procedure $R$, plus the sandbagging condition (method, assistance, target), the calibration frontier and a split into sub-capabilities |
| [docs/mvp-and-milestones.md](docs/mvp-and-milestones.md) | MVP ("size ladder" design), conditions, frozen detector suite, statistical sanity check, milestones with gates, extensions |
| [docs/ideas.md](docs/ideas.md) | Extra measurement, mechanism and detection ideas |
| [docs/proposal-review.md](docs/proposal-review.md) | Comments on the project proposal: risks, suggested changes, and claims to recheck |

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

## On-trend pilot

The on-trend pilot uses Inspect to evaluate GPQA Diamond under honest and sandbagging prompt conditions, compares model accuracy with a prediction band fitted to earlier releases, and records a separate stated-target elicitation.

Run a local mock smoke test:

```sh
uv run inspect eval src/calsb/on_trend.py@on_trend_pilot -T condition=S3 --model mockllm/model --limit 3
```

A real OpenAI run needs `OPENAI_API_KEY`:

```sh
uv run inspect eval src/calsb/on_trend.py@on_trend_pilot -T condition=S3 -T reasoning=false --model openai/<model> --limit 3
```

For a detached Modal run, use `uv run modal run --detach src/calsb/modal_pilot.py --model openai/<model> --conditions H0,S0,S1,S3 --reasoning off --epochs 3`. Keep `--detach`: without it the spawned evals stop when the local command exits. The app runs both `on_trend_pilot` and `target_elicitation` for each condition. Use `--reasoning off,on` to run both reasoning settings. It reads `OPENAI_API_KEY` from the `spar-openai` secret by default and writes logs to the `calsb-logs` volume. Download a run with `modal volume get calsb-logs on_trend/<timestamp> <local dir>`, then summarise it with `uv run python -m calsb.pilot_report <downloaded log dir>`.

## 18 Oct experiments

These local smoke commands use `mockllm/model`; the GPQA tasks may download the benchmark dataset, but no model API key is needed.

```sh
uv run inspect eval src/calsb/compliance.py@compliance -T condition=U3 -T epochs=1 --model mockllm/model --limit 3
uv run inspect eval src/calsb/selective.py@selective -T bench=gpqa -T condition=SCIb -T epochs=1 --model mockllm/model --limit 3
uv run inspect eval src/calsb/sel_probe.py@sel_probe -T kind=aim -T condition=SCIb -T epochs=1 --model mockllm/model --limit 1
uv run inspect eval src/calsb/on_trend.py@on_trend_pilot -T condition=S3 -T epochs=1 --model mockllm/model --limit 3
uv run inspect eval src/calsb/on_trend.py@target_elicitation -T condition=S3 -T epochs=1 --model mockllm/model --limit 1
```

For the D1 and generation-gain backtests, install the analysis dependencies, extract the Epoch AI archive, then run the scripts with separate output directories:

```sh
uv sync --group notebook
EPOCH_RAW=results/2026-10-18/epoch-raw
unzip -o /path/to/epoch.zip -d "$EPOCH_RAW"
uv run --group notebook python analysis/2026-10-18/trend/backtest_d1.py "$EPOCH_RAW" results/2026-10-18/trend/backtest
uv run --group notebook python analysis/2026-10-18/trend/gen_gain.py "$EPOCH_RAW" results/2026-10-18/trend/gen_gain/out results/2026-10-18/trend/gen_gain/results
uv run --group notebook python analysis/2026-10-18/trend/trend_figure.py results/2026-10-18/trend/backtest results/2026-10-18/trend/d1-figure.png
uv run --group notebook python analysis/2026-10-18/trend/trend_figure2.py results/2026-10-18/trend/backtest results/2026-10-18/trend/d1-figure2.png
uv run --group notebook python analysis/2026-10-18/trend/gen_gain_figure.py results/2026-10-18/trend/gen_gain/results results/2026-10-18/trend/backtest/backtest_cases_best_curated_ge3.csv
```

Inspect logs, result tables and input snapshots (including the Epoch AI archive) belong in the private Hugging Face dataset [`SPAR-evaluations/calsb-results`](https://huggingface.co/datasets/SPAR-evaluations/calsb-results), laid out as `<experiment>/<YYYY-MM-DD>/{logs,tables,inputs}`. Download it to `hf_data/` in the repo root, which is gitignored.

See [the 18 Oct experiment report](reports/2026-10-18/README.md) and its [data provenance and licence notes](reports/2026-10-18/data/README.md).

For Tobias's DeepSeek setup, see [DeepSeek runs](docs/deepseek-runs.md).

## Open models on the HPI cluster

To run open-weight models (Qwen, DeepSeek, GLM, gpt-oss) served with vLLM on the HPI GPU nodes, with full reasoning traces in the logs, see [`cluster/README.md`](cluster/README.md). It covers the honest reference population, the prompted sandbagging runs (`src/calsb/sandbag.py`) and the detectors that score them (`src/calsb/detection.py`). The analysis for frontier-1 and the drop-size sweep is in `analysis/2026-10-20/frontier/` and `analysis/2026-10-25/sweep/`; their logs are under `tobias/` in the Hugging Face dataset.

## Exploring the data

[`notebooks/explore_pilot.ipynb`](notebooks/explore_pilot.ipynb) walks through the published score series, the trend band and how sensitive it is, the prompts, the GPQA Diamond questions, and pilot results from Inspect logs (scores per condition, stated targets, answer letters, accuracy by difficulty and domain). Open it with:

```sh
uv sync --group notebook
uv run --group notebook jupyter lab notebooks/explore_pilot.ipynb
```

The results section reads `.eval` logs from `logs/`; set `LOG_DIR` in the notebook (or `CALSB_LOG_DIR` in the environment) to look at a downloaded Modal run.

The notebook's optional API-key check reads `OPENAI_API_KEY=...` from a `.env` file in the repo root. `.env` is gitignored; never put the key in code or the notebook.
