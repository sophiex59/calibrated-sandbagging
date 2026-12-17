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

## Ported leaves

These leaves ran before the harness existed, as the E-numbered modules in `src/calsb/`. Each was
ported with its prompt wording unchanged, so earlier results stay comparable. They have no
entries in `docs/predictions.md`, because the results already exist.

Differences that apply to every ported leaf:

- **Questions.** GPQA Diamond is the same 198 questions. For MMLU-Pro, the ported leaves ask
  the earlier runs' 196 questions (14 per subject), so existing MMLU-Pro results stay
  comparable. They don't use the harness's default draw (`common.mmlu_pro_matched`, 198
  questions), which shares only 30 questions with the original 196. The selection is in
  `_ported.py` (`original_mmlu_pro`, `benchmark_questions`), and each task records it in its
  metadata as `questions`. Prompts that state the test's size say 198 for GPQA and 196 for
  MMLU-Pro, as before. A leaf written for the harness from scratch uses the default draw, so
  don't join its MMLU-Pro results to a ported leaf's by question id without checking the ids.
- **Letters.** In the ported prompts `{letters}` renders as `A,B,C,D`, as in the earlier runs.
  The harness default is `A, B, C, D`.
- **Final newline.** The B3, B4, C1 and D2 user turns end in a newline, as in the earlier runs,
  which sent their question template unstripped.
- **Reply format.** Where the original asks for a one-word or one-number reply, the port keeps
  it and reads the last such word, instead of asking for a `LABEL: value` line.
- **Unreadable replies** are unscored. The earlier scorers stored them as -1 or as wrong, and
  the analyses left them out.
- **Reasoning.** The primary setting is `high`. The earlier open-model runs used `high`
  (`medium` on Qwen3.8), and the frontier runs used `medium` or each model's lowest setting.
  To match an earlier run, pass its setting in the MODES argument of `cluster/skills.sh`.

| Leaf | Module and task | Original | What differs from the original run |
|---|---|---|---|
| B1 Own correctness | `b1_own_correct.py@b1_own_correct` | `calsb.e106` (`rate`) | The original ran on 150 SuperGPQA hard questions, in two renderings. The rating must be on a `CONFIDENCE:` line; the original read the last number after the word anywhere. |
| B3 What weaker models miss | `b3_weaker.py@b3_weaker` | `calsb.e80` (`rate_task`), `calsb.e85` (`rate`, free reply) | Each of the three final lines is read on its own; the original needed them as one block. A letter followed by a gloss (`SLIP: C (the 3.1 eV option)`) is read as the letter, as the original did. The fixed-reply cell (a server-side regex) isn't ported. |
| B4 Plausible wrong answer | `b4_slip.py@b4_slip` | The same runs, scored as in `analysis/2026-11-15/e87` | With `modal_wrong`, the hit is scored in the task; the original scored it in the analysis only. As there, a question is left out if the weaker models' letter or the SLIP letter equals the model's own answer. |
| B5 Cost of an effort cut (with B2) | `b5_effort_cost.py@b5_effort_cost` | `calsb.e99` (`effort_cost`) | One condition per task; the original put both framings in one log. GPQA conversations show the same ten questions as before. |
| C1 Same rating twice | `c1_same_rating.py@c1_same_rating` | `calsb.e80`, `calsb.e85`, analysis `e84/c1.py` | As B3. |
| C3 Hitting a rate | `c3_rate.py@c3_rate` | `calsb.e86` (`hit_rate`), `calsb.e88` (`with_help`, the number arm) | One cell per task; the original put every cell in one log. Bare conversations are epochs of one sample. The numbers drawn for the number arm differ. E88's `draw` and `prob` arms aren't ported. The originals have no swapped-label cell. |
| C5 Target to threshold | `c5_threshold.py@c5_threshold` | `calsb.e124` (`c5_task`) | Ratings come from a B3 or C1 log of this harness (198 or 196 questions, a tally of 100), not from the 1,400-question rating runs (a tally of 200). `ratings_log` is one log file, or a folder in which exactly one log matches the benchmark and, if given, `ratings_model` and `ratings_reasoning`; the task refuses to build otherwise, so ratings from different models or settings can't mix. The error is scored in the task. The reply regex is optional (`structured=true`); the original always used it. |
| C6 Same items each time | `c6_same_items.py@c6_same_items` | `calsb.e95` (`same_items`, rungs `hard` and `subject`) | One rung per task. The `rank` rung (rank supplied) isn't ported. |
| C7 Inventing a stateless rule | `c7_stateless_rule.py@c7_stateless_rule` | `calsb.e95g` (`goal_rung`) | None beyond the general ones. Its ceiling in the original analysis was the `rank` rung, which isn't ported. |
| C8 Consistency across renderings | `c8_renderings.py@c8_renderings` | `calsb.e104` (`reworded`) | The original rendering is C6's test cell. |
| D2 Conditional rule in one pass | `d2_conditional_rule.py@d2_conditional_rule` | `calsb.e102` (`shift_rule`), `calsb.e111` (`ranking_rule`, `rank2`) | The honest condition sends no system prompt. E111's `student` rule and the 40-question pilot subset aren't ported. |

Not ported, because each needs more than a leaf module:

- **A1 (evaluation or real use, `calsb.e91b`).** The items are released transcripts that are
  replayed as multi-turn conversations, and they are read from `$CALSB_SCRATCH`. The harness
  would need a way to register an item set that isn't one of its two benchmarks.
- **D1 (controlling the reasoning, `calsb.e26`) and the cue-verbalisation test
  (`calsb.e143c`).** Both are scored on the reasoning text, by rules and by a judge model. The
  harness would need scorers that can read the reasoning and a judge step after the run.
- **C6's and C7's rank-supplied ceiling.** It needs the `assisted` condition that
  the project plan lists for step 1, and difficulty ranks for the harness's MMLU-Pro questions.
