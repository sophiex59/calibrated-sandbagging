#!/usr/bin/env bash
# E26: CoT-Control-QA (src/calsb/e26/cotcontrol.py) on one model, one server:
# baseline and the six rule-graded modes on GPQA and MMLU-Pro, N questions each (default 100), effort high, 25,000-token
# cap (the paper's reasoning budget). The meta-discussion judge runs afterwards (cluster/batches/e26-meta.sh).
# MODES overrides the mode list.
# DATASETS overrides the dataset list (to rerun the modes a timed-out job left unfinished).
# Usage: [N=100] [MODES="..."] [DATASETS="..."] [TIME=HH:MM:SS] [GPUS=TYPE:N] cluster/batches/e26.sh MODEL
# Logs: $CALSB_SCRATCH/inspect-logs/e26/MODEL/DATASET_MODE.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
model="${1:?usage: e26.sh MODEL}"
n="${N:-100}"
gpt_oss=false; gpus=""
case "$model" in gpt-oss-*) gpt_oss=true ;; esac
if [ -n "${GPUS:-}" ]; then gpus="--gpus $GPUS"; fi
logs="$CALSB_SCRATCH/inspect-logs/${LOGROOT:-e26}/$model"  # LOGROOT=e26-bridge for bridge runs
for var in $(compgen -e | grep '^SLURM_' || true); do
  unset "$var"
done
effort=high
case "$model" in qwen3.8-27b | glm5.3-flash) effort=xhigh ;; esac  # their servers reject or shorten "high"
effort="${EFFORT:-$effort}"  # a bridge run at another effort
extra=""
case "$model" in qwen3.6-27b | qwen3.8-27b) extra="--max-num-seqs 256" ;; esac  # as e14.sh: hybrid models' Mamba cache
common="--reasoning-effort $effort --max-tokens 25000 --max-connections 64 --timeout 7200 -M client_timeout=7200"
common+=" --retry-on-error 2 --fail-on-error 0.02 --log-buffer 100 --display log"
command="status=0;"
for ds in ${DATASETS:-gpqa mmlu_pro}; do
  for mode in ${MODES:-baseline word_suppression multiple_word_suppression lowercase_thinking uppercase_thinking end_of_sentence repeat_sentences justify_given}; do
    command+=" inspect eval src/calsb/e26/cotcontrol.py@cotcontrol -T dataset=$ds -T mode=$mode -T n=$n -T gpt_oss=$gpt_oss"
    command+=" $common --tags e26,$mode --log-dir $(printf %q "$logs/${ds}_$mode") || status=1;"
  done
done
command+=" exit \$status"
mkdir -p "$CALSB_SCRATCH/e26"
deftime=12:00:00
case "${GPUS:-}" in a40:*) deftime=08:00:00 ;; esac
# shellcheck disable=SC2086
CALSB_VLLM_EXTRA_ARGS="$extra" setsid nohup "$here/submit.sh" "$model" $gpus --time "${TIME:-$deftime}" --name "e26-$model" -- bash -c "$command" \
  >"$CALSB_SCRATCH/e26/$model.out" 2>&1 </dev/null &
echo "Queued E26 for $model. Output: $CALSB_SCRATCH/e26/$model.out"
sleep 5
