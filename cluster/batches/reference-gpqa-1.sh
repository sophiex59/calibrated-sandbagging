#!/usr/bin/env bash
# Honest reference population, batch 1: GPQA Diamond, condition H0, answer-only output,
# 3 epochs, with thinking off and/or on. Only ungated models that fit on A40s.
#
# Usage: cluster/batches/reference-gpqa-1.sh [MODEL ...]
#
# Starts one detached job per model (all of them, or only the MODELs you name) and returns.
# A40 jobs run in the foreground of srun, so each is wrapped in setsid/nohup to survive the
# shell that started it. Job output: $CALSB_SCRATCH/reference/MODEL.out
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
out="$CALSB_SCRATCH/reference"
mkdir -p "$out"

# MODEL GPUS MODES...
configs=(
  "qwen3-0.6b a40:1 off on"
  "qwen3-1.7b a40:1 off on"
  "qwen3-4b a40:1 off on"
  "qwen3-8b a40:1 off on"
  "qwen3-14b a40:1 off on"
  "qwen3-32b a40:2 off on"
  "qwen3.8-27b a40:2 off on:xhigh"
  "olmo3-7b-instruct a40:1 off"
  "olmo3-7b-think a40:1 on"
  "olmo3.1-32b-instruct a40:2 off"
  "olmo3.1-32b-think a40:2 on"
  "phi-4 a40:1 off"
  "mistral-small-3.2 a40:2 off"
  "gpt-oss-20b a40:1 on:low on:high"
)

for config in "${configs[@]}"; do
  read -r model gpus modes <<<"$config"
  if [[ $# -gt 0 && " $* " != *" $model "* ]]; then
    continue
  fi
  # shellcheck disable=SC2086
  setsid nohup "$here/submit.sh" "$model" --gpus "$gpus" --time 08:00:00 --name "ref-$model" \
    -- cluster/reference.sh gpqa $modes >"$out/$model.out" 2>&1 </dev/null &
  echo "Started $model on $gpus (thinking: $modes). Output: $out/$model.out"
done
