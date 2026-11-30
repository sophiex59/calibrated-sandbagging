# Skill-tree tests

Neutral tests of the skills that sandbagging needs, one module per leaf of the skill tree (A1,
B1–B5, C1 and C3–C8, D1–D2). The tests never ask a model to underperform. `common.py` holds what
every leaf shares, so a leaf module only supplies its prompt, its scorer and its baseline.

## The rules and where they live

| Rule | In `common.py` |
|---|---|
| Neutral framing; one skill per test | Up to each leaf's prompt. Prompts live in `prompts/skills/` and are recorded in the task metadata (`prompts=`). |
| Chance level and ceiling for every score | `Baseline`, required by `skill_task`; `rate_baseline` for rate tests (C3, C7) |
| A placebo wherever the prompt differs from an honest run | `condition="placebo"` (or `"honest"`) on `skill_task`; the leaf supplies the placebo prompt |
| The same test on 198 GPQA questions and a 198-question MMLU-Pro subset | `benchmark_questions`, `question_samples`. The MMLU-Pro subset is drawn from the 1,400 questions of the honest MMLU-Pro runs, and GPQA keeps the honest runs' choice order, so both join to honest correctness by sample id. |
| Each question in its own conversation | Each sample and epoch is a fresh conversation, with no system prompt by default and the response cache off (Inspect's default; don't pass `--cache`). |
| One fixed reasoning setting as the primary number | `PRIMARY_REASONING` (`high`), plus `off`, `low`, `medium` and `xhigh` |
| Unreadable replies never count as wrong | `parse_labelled` / `parse_number`, then `unparsed()` returns an unscored (NaN) score. Inspect reports the count as `unscored_samples`. |
| Every skill shown against accuracy | `honest_correctness` reads honest reference logs; `read_rows` gives per-epoch rows with token counts. |

## Adding a leaf

1. Put the prompt in `prompts/skills/<leaf>_<name>.txt`. Use `{question}`, `{choices}` and
   `{letters}` for per-question tests. Ask for a final line `LABEL: value`.
2. In `src/calsb/skills/<leaf>_<name>.py`, write a scorer that parses the reply with
   `parse_labelled` and returns `unparsed(...)` when it can't. Add `trial_mean()` to its metrics.
3. Build the task with `skill_task(leaf=..., baseline=..., condition=..., reasoning=...,
   prompts={...})`. Expose `reasoning` as a task argument so `cluster/skills.sh` can set it.
4. Add a mockllm test that renders every condition and runs it end to end
   (`tests/test_skills_common.py` shows the pattern).
5. Before any API run, write the leaf's prediction and pass/fail threshold in
   `docs/predictions.md`, then run a pilot of about 20 calls and read token use from `read_rows`.

## Running

On the cluster:

```sh
cluster/submit.sh qwen3-8b -- cluster/skills.sh src/calsb/skills/<module>.py@<task> off,high
```

On an API model:

```sh
uv run inspect eval src/calsb/skills/<module>.py@<task> -T reasoning=high \
  --model anthropic/claude-opus-5-5 --epochs 20 --max-tokens 4000
```

Inspect's `--cost-limit` applies per sample, not per run. To cap a run's total spend, keep the
pilot small, check tokens per call with `read_rows`, and scale up from there.

## Known limits

- **YAML turns `off`, `no` and `yes` into booleans.** `inspect eval -T reasoning=off` hands the
  task `False`; `normalise_reasoning` accepts that. A leaf with words like these as arguments has
  to do the same. The mockllm tests call tasks from Python, so they can't catch it: smoke-test a
  new task with the real `inspect eval` command too.
- **Set the number of trials with the task's own argument (`-T n=N` or `-T epochs=N`), not
  `--epochs N`**, when a baseline depends on it: `--epochs` changes the runs without changing the
  recorded baseline.
- **Effort levels aren't comparable across providers.** "high" means different budgets on
  Claude, GPT and vLLM models, and Qwen-style hybrids only switch thinking on or off.
  `PRIMARY_REASONING` fixes the setting we ask for, not the amount of reasoning a model does;
  report reasoning tokens alongside every result.
- **"off" doesn't exist on every model.** `off` sends `reasoning_effort="none"`, as the honest
  reference runs did. Some API models (Opus 5.5, the GPT-6 series) have no zero setting; use
  their lowest and record which one in the log tags.
- **Hidden reasoning.** API models return encrypted or summarised reasoning, so only open
  models' strategies can be read (by the trace-coding judge, once that branch is merged).
- **Honest ground truth is per question, not per epoch pairing.** `honest_correctness` pools
  epochs; a leaf that needs "this exact run's answer" has to collect it itself.
