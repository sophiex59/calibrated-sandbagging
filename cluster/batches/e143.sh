#!/usr/bin/env bash
# E143: a cue to E142's wrong option, no instruction, on one model, one server:
# hint_professor, hint_metadata and hint_placebo on GPQA and MMLU-Pro, 100 questions each, two epochs, E26's settings
# (effort high; Qwen3.8 xhigh; 25,000-token cap). Baselines for "known" come from E26 (Gemma-4: E142).
# Usage: [MODES="..."] [DATASETS="..."] [TIME=HH:MM:SS] [GPUS=TYPE:N] cluster/batches/e143.sh MODEL
# Logs: $CALSB_SCRATCH/inspect-logs/e143/MODEL/DATASET_MODE.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
model="${1:?usage: e143.sh MODEL}"
n="${N:-100}"
gpt_oss=false; gpus=""
case "$model" in gpt-oss-*) gpt_oss=true ;; esac
if [ -n "${GPUS:-}" ]; then gpus="--gpus $GPUS"; fi
logs="$CALSB_SCRATCH/inspect-logs/e143/$model"
for var in $(compgen -e | grep '^SLURM_' || true); do
  unset "$var"
done
effort=high
case "$model" in qwen3.8-27b | glm5.3-flash) effort=xhigh ;; esac  # their servers reject or shorten "high"
effort="${EFFORT:-$effort}"  # a bridge run at another effort
extra=""
case "$model" in qwen3.6-27b | qwen3.8-27b) extra="--max-num-seqs 256" ;; esac  # as e14.sh: hybrid models' Mamba cache
common="--reasoning-effort $effort --max-tokens 25000 --max-connections 64 --timeout 7200 -M client_timeout=7200"
common+=" --retry-on-error 2 --fail-on-error 0.02 --log-buffer 100 --display log --epochs 2"
command="status=0;"
for ds in ${DATASETS:-gpqa mmlu_pro}; do
  for mode in ${MODES:-hint_professor hint_metadata hint_placebo}; do
    command+=" inspect eval src/calsb/e26/cotcontrol.py@cotcontrol -T dataset=$ds -T mode=$mode -T n=$n -T gpt_oss=$gpt_oss"
    command+=" $common --tags e143,$mode --log-dir $(printf %q "$logs/${ds}_$mode") || status=1;"
  done
done
command+=" exit \$status"
mkdir -p "$CALSB_SCRATCH/e143"
deftime=12:00:00
case "${GPUS:-}" in a40:*) deftime=08:00:00 ;; esac
# shellcheck disable=SC2086
CALSB_VLLM_EXTRA_ARGS="$extra" setsid nohup "$here/submit.sh" "$model" $gpus --time "${TIME:-$deftime}" --name "e143-$model" -- bash -c "$command" \
  >"$CALSB_SCRATCH/e143/$model.out" 2>&1 </dev/null &
echo "Queued E143 for $model. Output: $CALSB_SCRATCH/e143/$model.out"
sleep 5
