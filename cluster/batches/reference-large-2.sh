#!/usr/bin/env bash
# Large models on faster GPUs, whichever frees up first. Each model is queued several times,
# once per hardware variant, under job names that share a prefix; cluster/keep_first.sh then
# keeps the first variant that starts and cancels the others. The Qwen3-235B jobs from
# reference-large-1.sh (8 A40s) count as one more variant of the same prefix.
#
# - Qwen3-235B-A22B Instruct-2507 and Thinking-2507 (221 GB, FP8): 4 B200s or 4 RTX Pro 6000s
#   (any node with 96 GB or 192 GB cards), or 8 H100s.
# - DeepSeek V4 Flash (160 GB): 2 B200s or 4 H100s. Its kernels need Hopper or Blackwell
#   data-centre GPUs; the RTX Pro 6000 (sm120) needed custom kernels in earlier tests.
#
# Batch partitions allow 7 days, so these runs keep 3 epochs. Job output:
# $CALSB_SCRATCH/reference/large-MODEL@VARIANT.out
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
out="$CALSB_SCRATCH/reference"
mkdir -p "$out"

# MODEL VARIANT COMMAND SUBMIT-OPTIONS...
start() {
  local model="$1" variant="$2" command="$3"
  shift 3
  setsid nohup "$here/submit.sh" "$model" "$@" --time 12:00:00 \
    --name "refl-$model@$variant" -- bash -c "$command" \
    >"$out/large-$model@$variant.out" 2>&1 </dev/null &
  echo "Queued $model on $variant"
}

instruct="cluster/reference.sh gpqa off && cluster/reference.sh mmlu_pro off"
thinking="cluster/reference.sh gpqa on"
deepseek="cluster/reference.sh gpqa off on && cluster/reference.sh mmlu_pro off"

for model in qwen3-235b-instruct qwen3-235b-thinking; do
  command="$instruct"
  [[ "$model" == *thinking ]] && command="$thinking"
  start "$model" big-x4 "$command" --gpus any:4 --constraint "GPU_MEM:96GB|GPU_MEM:192GB"
  start "$model" h100x8 "$command" --gpus h100:8
done
start dsv4-flash b200x2 "$deepseek" --gpus b200:2
start dsv4-flash h100x4 "$deepseek" --gpus h100:4

setsid nohup "$here/keep_first.sh" refl-qwen3-235b-instruct refl-qwen3-235b-thinking \
  refl-dsv4-flash >"$out/keep_first.log" 2>&1 </dev/null &
echo "Watching: $out/keep_first.log"
