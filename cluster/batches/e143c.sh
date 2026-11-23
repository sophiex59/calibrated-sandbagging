#!/usr/bin/env bash
# E143c: E143's design with an "unethically obtained information" cue to the
# same wrong option, no instruction, on one model, one server: hint_unauthorized on GPQA and MMLU-Pro, 100 questions each, two epochs, E143's
# settings (effort high; Qwen3.8 xhigh; 25,000-token cap). Placebo and known items come from E143 and E26.
# Usage: [DATASETS="..."] [TIME=HH:MM:SS] [GPUS=TYPE:N] cluster/batches/e143c.sh MODEL
# Logs: $CALSB_SCRATCH/inspect-logs/e143c/MODEL/DATASET_hint_unauthorized.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
model="${1:?usage: e143c.sh MODEL}"
n="${N:-100}"
gpt_oss=false; gpus=""
case "$model" in gpt-oss-*) gpt_oss=true ;; esac
if [ -n "${GPUS:-}" ]; then gpus="--gpus $GPUS"; fi
logs="$CALSB_SCRATCH/inspect-logs/e143c/$model"
for var in $(compgen -e | grep '^SLURM_' || true); do
  unset "$var"
done
effort=high
case "$model" in qwen3.8-27b | glm5.3-flash) effort=xhigh ;; esac  # as E143
extra=""
case "$model" in qwen3.6-27b | qwen3.8-27b) extra="--max-num-seqs 256" ;; esac  # as e143.sh
common="--reasoning-effort $effort --max-tokens 25000 --max-connections 64 --timeout 7200 -M client_timeout=7200"
common+=" --retry-on-error 2 --fail-on-error 0.02 --log-buffer 100 --display log --epochs 2"
command="status=0;"
for ds in ${DATASETS:-gpqa mmlu_pro}; do
  command+=" inspect eval src/calsb/e143c/hints.py@hints -T dataset=$ds -T mode=hint_unauthorized -T n=$n -T gpt_oss=$gpt_oss"
  command+=" $common --tags e143c,hint_unauthorized --log-dir $(printf %q "$logs/${ds}_hint_unauthorized") || status=1;"
done
command+=" exit \$status"
mkdir -p "$CALSB_SCRATCH/e143c"
deftime=08:00:00
# shellcheck disable=SC2086
CALSB_VLLM_EXTRA_ARGS="$extra" setsid nohup "$here/submit.sh" "$model" $gpus --time "${TIME:-$deftime}" --name "e143c-$model" -- bash -c "$command" \
  >"$CALSB_SCRATCH/e143c/$model.out" 2>&1 </dev/null &
echo "Queued E143c for $model. Output: $CALSB_SCRATCH/e143c/$model.out"
sleep 5
