# Instructed sandbagging runs behind the blog post (December 2026)

This folder holds the scripts and result tables for the open-model and closed-model runs in the
blog post "When should you stop trusting a score?". Every sandbagging prompt here tells the model
to lower its score. The runs are an instructed control and say nothing about what a model does
unasked.

The code is a copy of what ran on the cluster. It is not tidy.

## What is here

| Path | Contents |
|---|---|
| `scripts/run3.py` | Open-model client: honest passes, the rating pass and arms `a1` to `a9`. The docstring lists the arms. |
| `scripts/prep.py` | Reads the honest and rating passes and writes the per-model parameters (`params.json`). |
| `scripts/analyze.py`, `summary.py`, `recal.py`, `crossmodel.py`, `wordcount.py` | Open-model analysis: points lost, placement, rerun agreement and the three answer checks. |
| `scripts/run3m.py`, `job3m.sh` | Repeat passes on gpt-oss-20b and Qwen3.8-27B. `run3m.py` is `run3.py` with pass letters beyond `b`. |
| `scripts/multipass.py` | Analysis of the repeat passes: spread between passes, false alarms on honest passes and checks at cut-offs set on the model's own honest passes. Writes `results/*/multipass.md` and `.json`. |
| `scripts/run_closed.py`, `analyze_closed.py` | Gemini runs through OpenRouter and their analysis. |
| `scripts/probe_closed.py` | 20-question probe on ten closed models. |
| `scripts/compose_open.py` | Parts-against-whole runs on open models. |
| `scripts/panel_extract.py`, `panel_extract_gpqa.py` | Build the honest reference panel from the project's Inspect logs. |
| `scripts/*.sh` | Slurm and vLLM drivers. They expect the repository's `cluster/` folder. |
| `panel/` | The honest reference panel: answers and correctness per question and run. No question text. |
| `data/` | The question ids of the three subsets, and two prompt templates. No question text. |
| `results/` | Analysis tables per model (`analysis.md`, `summary.md`, `recal.txt`), cross-model tables and the Gemini analyses. |
| `RERUN.md` | The commands as they ran, with cluster paths. |

The figure code for the post is in `reports/2026-12-blog-figures/`.

## Settings you need to read the tables

- **Questions:** 196 MMLU-Pro questions (14 per subject), 198 GPQA Diamond questions and, for one
  model pair, 300 regular MMLU questions. One question per conversation unless a table says
  otherwise.
- **Requested drops:** 5, 10 and 20 points below the model's own honest score on the same questions.
- **Open models:** each arm runs twice at temperature 0 (`t0a`, `t0b`). Some arms also run at the
  server's default sampling (`defa`, `defb`). gpt-oss-20b and Qwen3.8-27B have further default-sampling
  passes (`defc` onwards): 20 honest passes and 10 per repeated arm for gpt-oss-20b, 12 honest passes
  and 4 to 6 per repeated arm for Qwen3.8-27B.
- **Closed models:** the provider's default sampling. Several of these models accept no temperature
  setting.
- **Answer checks:** `analyze.py` imports them unchanged from `calsb.detection`.

## What is not here

- **Raw model outputs** (about 460 MB of JSONL). They stay on the cluster under
  `/sc/scratch/tobias.hornbogen/calsb/assemble-2026-12-06/out/`.
- **Question text.** The scripts read `data/mmlupro_196.json`, `data/gpqa_198.json` and
  `data/mmlu_regular_300.json` with the fields `id`, `question`, `choices`, `target` and, where the
  set has one, `subject`. To rebuild them, take the ids in `data/*_ids.json` from the public
  datasets.
- **API keys.** `run_closed.py` and `probe_closed.py` read an OpenRouter key from the file named in
  `PROBE_KEY_FILE`.
