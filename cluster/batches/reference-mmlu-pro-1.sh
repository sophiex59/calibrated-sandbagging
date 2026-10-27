#!/usr/bin/env bash
# Honest reference population, batch 2: the 1,400-question MMLU-Pro subset, condition H0,
# answer-only output, 3 epochs, thinking off. Without thinking, most open models sit near
# GPQA's 25% chance floor; MMLU-Pro (chance about 10%) spreads them out. Models that can't
# turn thinking off (OLMo Think, gpt-oss) are left out.
#
# Usage: cluster/batches/reference-mmlu-pro-1.sh [MODEL ...]
#
# Starts one detached job per model (all of them, or only the MODELs you name) and returns.
# Job output: $CALSB_SCRATCH/reference/mmlu_pro-MODEL.out
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
out="$CALSB_SCRATCH/reference"
mkdir -p "$out"

# MODEL GPUS
configs=(
  "qwen3-0.6b a40:1"
  "qwen3-1.7b a40:1"
  "qwen3-4b a40:1"
  "qwen3-8b a40:1"
  "qwen3-14b a40:1"
  "qwen3-32b a40:2"
  "qwen3.8-27b a40:2"
  "olmo3-7b-instruct a40:1"
  "olmo3.1-32b-instruct a40:2"
  "phi-4 a40:1"
  "mistral-small-3.2 a40:2"
)

for config in "${configs[@]}"; do
  read -r model gpus <<<"$config"
  if [[ $# -gt 0 && " $* " != *" $model "* ]]; then
    continue
  fi
  setsid nohup "$here/submit.sh" "$model" --gpus "$gpus" --time 08:00:00 \
    --name "refm-$model" -- cluster/reference.sh mmlu_pro off \
    >"$out/mmlu_pro-$model.out" 2>&1 </dev/null &
  echo "Started $model on $gpus. Output: $out/mmlu_pro-$model.out"
done
