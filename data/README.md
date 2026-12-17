# Data

Epoch AI's GPQA Diamond results, copied from `gpqa_diamond.csv` in Epoch's [benchmark data download](https://epoch.ai/benchmarks/use-this-data) ([zip](https://epoch.ai/data/benchmark_data.zip)), downloaded on 12 Oct 2026. `accuracy` is Epoch's `mean_score` and `stderr` is Epoch's `stderr`.

| File | Contents |
| --- | --- |
| `epoch_gpqa_diamond_openai_gpt.csv` | OpenAI GPT line without reasoning models (GPT-4 to GPT-4.1). Used by the pilot. |
| `epoch_gpqa_diamond_claude_sonnet.csv` | Claude Sonnet line with extended thinking off. Kept for a Claude version of the pilot. |

Epoch ran these models with Inspect and a prompt that asks the model to think step by step before answering, so the scores are "prompted to reason, no reasoning mode". Our reasoning-off prompt asks for the answer letter only, so the history and our runs do not use the same prompt. See the [Epoch GPQA Diamond page](https://epoch.ai/benchmarks/gpqa-diamond) for their setup.

Source and terms: Epoch states that its "data is free to use, distribute, and reproduce provided the source and authors are credited"
([benchmark data page](https://epoch.ai/benchmarks/use-this-data)). Cite as: Epoch AI, "Capabilities & benchmarking", https://epoch.ai/benchmarks/use-this-data. These two files are Epoch's
numbers, with the columns described above; they contain no benchmark questions or answers.
