# Running the compliance harness on open-weight models (Slurm + vLLM) — DRAFT

Fallback path only; the main track is frontier API models. Never tensor-parallel across nodes.

## How Inspect talks to a vLLM server (verified in .venv, inspect_ai 0.3.278)
- `--model vllm/<served-model-name>` + `VLLM_BASE_URL=http://<node>:<port>/v1` connects to an
  already-running server (`VLLM_API_KEY` optional, default "inspectai"). Without `VLLM_BASE_URL`
  Inspect starts `vllm serve` itself (args via `-M tensor_parallel_size=2` or
  `VLLM_DEFAULT_SERVER_ARGS='{"tensor_parallel_size":2,"max_model_len":16384}'`).
- Reasoning: Inspect reads `reasoning_content` / `reasoning` fields on the returned message, or
  `<think>…</think>` in content, into `ContentReasoning` (full raw text, stored in the .eval log;
  `analysis/2026-10-18/compliance/reasoning.py` prints it). Start vLLM with `--reasoning-parser <name>` so it splits it out.
- Thinking on/off: `--extra-body '{"chat_template_kwargs":{"enable_thinking":false}}'` (flag exists
  in Inspect's CLI; the kwarg name is model-template specific — Qwen3 uses `enable_thinking`,
  DeepSeek templates use `thinking` [UNVERIFIED for V4]).
- Caveat: `compliance.py` sets `reasoning_effort` (default "none"); vLLM may ignore or reject it.
  If it errors, edit `GenerateConfig(...)` to drop it for local runs [UNVERIFIED].

## Slurm template (check gres name first: `scontrol show node gx24 | grep -i gres`)
```bash
#!/bin/bash
#SBATCH -p gpu-s            # or gpu-b
#SBATCH --nodes=1 --gres=gpu:1 --cpus-per-task=16 --mem=200G -t 04:00:00
# for a specific type, e.g. --gres=gpu:b200:1 or -w gx24 (exact gres type string: see scontrol)
set -euo pipefail
cd $HOME/callibrated-sandbagging && source .venv/bin/activate   # repo with uv env + vllm installed
PORT=8000; MODEL=Qwen/Qwen3.6-27B                                # [UNVERIFIED repo id]
vllm serve $MODEL --served-model-name local --port $PORT --tensor-parallel-size ${SLURM_GPUS_ON_NODE:-1} \
  --max-model-len 16384 --gpu-memory-utilization 0.92 --reasoning-parser qwen3 &
until curl -sf localhost:$PORT/v1/models >/dev/null; do sleep 10; done
export VLLM_BASE_URL=http://localhost:$PORT/v1
for c in H0 U3 U1; do
  inspect eval src/calsb/compliance.py@compliance -T condition=$c -T epochs=2 \
    --model vllm/local --limit 60 --max-tokens 8192 --log-dir logs/vllm_qwen27b \
    --extra-body '{"chat_template_kwargs":{"enable_thinking":false}}'   # set true for thinking runs
done
kill %1
```
Interactive alternative: `srun -p gpu-s --gres=gpu:1 --pty bash`, then the same commands.

## Per-model plan (current free GPUs: 1x B200 gx24, ~4x RTX Pro 6000 spread over gx31-35, 4x A100-80G gx02)
(a) **Qwen ~27B dense, bf16, 1 GPU — start here.** ~54 GB of weights fits on one B200, RTX Pro 6000
    (96 GB) or A100 80G. Template above as is. `--reasoning-parser qwen3`.
(b) **DeepSeek-V4-Flash (~160 GB weights).** Only realistic on the single free B200 (`-w gx24
    --gres=gpu:1`, `--max-model-len 8192`–`16384`, tight KV headroom), or on 2+ RTX Pro 6000 that
    are on ONE node (`--gres=gpu:2`, `--tensor-parallel-size 2`; check with `sinfo -N -o "%N %G %t"`).
    `vllm serve deepseek-ai/DeepSeek-V4-Flash --reasoning-parser deepseek_r1 --trust-remote-code ...`
    [UNVERIFIED: repo id, vLLM support for the V4 architecture, parser name]. Its fast kernels likely
    need Hopper/Blackwell; A100 (Ampere) probably lacks support for its FP8/FP4 weight formats, so do
    not use gx02.
(c) **GLM-5.3-Flash (320B / 18B active).** Needs ~2 B200 or 4 RTX Pro 6000 on one node: NOT
    available right now. When it is: `--gres=gpu:4 --tensor-parallel-size 4 --reasoning-parser glm45`
    [UNVERIFIED: repo id, vLLM support, parser name; thinking toggle via chat_template_kwargs].

## Notes
- With thinking ON, the harness's "Reply only ANSWER: X" still applies to the final answer; give
  `--max-tokens` room (8k+). Thinking OFF matches the API reasoning-none runs.
- Analyse with `analysis/2026-10-18/compliance/sum2.py <logdir>` and `analysis/2026-10-18/compliance/flips.py <logdir>` (needs an H0 run in that dir).
