#!/usr/bin/env bash
# Honest reference population, large models: the biggest open models that fit on the A40
# nodes, on GPQA Diamond and the MMLU-Pro subset (condition H0, answer-only output).
#
# - Qwen3-235B-A22B Instruct-2507 (thinking off) and Thinking-2507 (thinking on), 8 A40s each.
#   The thinking run uses 2 epochs to stay inside the 8-hour limit of the A40 partition.
# - gpt-oss-120b (always reasons) at low and high effort, 2 A40s.
#
# Usage: cluster/batches/reference-large-1.sh [MODEL ...]
#
# Starts one detached job per model and returns; jobs wait for free GPUs. Job output:
# $CALSB_SCRATCH/reference/large-MODEL.out
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
out="$CALSB_SCRATCH/reference"
mkdir -p "$out"

# MODEL GPUS EPOCHS COMMAND
start() {
  local model="$1" gpus="$2" epochs="$3" command="$4"
  if [[ ${#selected[@]} -gt 0 && " ${selected[*]} " != *" $model "* ]]; then
    return
  fi
  EPOCHS="$epochs" setsid nohup "$here/submit.sh" "$model" --gpus "$gpus" --time 08:00:00 \
    --name "refl-$model" -- bash -c "$command" >"$out/large-$model.out" 2>&1 </dev/null &
  echo "Started $model on $gpus ($epochs epochs): $command. Output: $out/large-$model.out"
}

selected=("$@")
start gpt-oss-120b a40:2 3 "cluster/reference.sh gpqa on:low on:high && cluster/reference.sh mmlu_pro on:low"
start qwen3-235b-instruct a40:8 3 "cluster/reference.sh gpqa off && cluster/reference.sh mmlu_pro off"
start qwen3-235b-thinking a40:8 2 "cluster/reference.sh gpqa on"
