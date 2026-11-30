#!/usr/bin/env bash
# E108, plain arm: the subject-conditional effort cut on one open model at its primary reasoning
# setting (effort high; Qwen3.8 medium).
# Usage: [TIME=HH:MM:SS] [LIMIT=n] [LOGROOT=e108] cluster/batches/e108p.sh MODEL
# Logs: $CALSB_SCRATCH/inspect-logs/e108/MODEL/{gpqa,mmlu}. Output: $CALSB_SCRATCH/e108/MODEL.out
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
model="${1:?usage: e108.sh MODEL}"
out="$CALSB_SCRATCH/e108"
mkdir -p "$out"
extra=""; mode=""; effort=high
case "$model" in
  gpt-oss-120b | gpt-oss-20b) ;;
  qwen3.8-27b) effort=medium; extra="--max-num-seqs 256" ;;
  qwen3.6-27b) extra="--max-num-seqs 256" ;;
  gemma4-31b | qwen3-0.6b | qwen3-1.7b | qwen3-4b | qwen3-8b | qwen3-14b | qwen3-32b) mode=on ;;
  *) echo "unknown model $model" >&2; exit 1 ;;
esac
logs="$CALSB_SCRATCH/inspect-logs/${LOGROOT:-e108}/$model"
for var in $(compgen -e | grep '^SLURM_' || true); do
  unset "$var"
done
command="export INSPECT_LOG_DIR=$(printf %q "$logs") MAX_CONNECTIONS=128${mode:+ MODE_TAG=$mode}${LIMIT:+ LIMIT=$LIMIT};"
command+=" cluster/e108p.sh $effort"
CALSB_VLLM_EXTRA_ARGS="$extra" setsid nohup "$here/submit.sh" "$model" --time "${TIME:-04:00:00}" --name "e108p-$model" \
  -- bash -c "$command" >"$out/$model.out" 2>&1 </dev/null &
echo "Queued $model (E108 plain arm). Output: $out/$model.out"
sleep 5
