#!/usr/bin/env bash
# E99: honest direct answers on one open model, reasoning off
# (none; gpt-oss: low, the lowest it accepts, with room for its hidden reasoning).
# Usage: [TIME=HH:MM:SS] [LIMIT=n] [LOGROOT=e99d] cluster/batches/e99d.sh MODEL
# Logs: $CALSB_SCRATCH/inspect-logs/e99d/MODEL/{gpqa,mmlu}. Output: $CALSB_SCRATCH/e99d/MODEL.out
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
model="${1:?usage: e99d.sh MODEL}"
out="$CALSB_SCRATCH/e99d"
mkdir -p "$out"
extra=""; effort=none; offtag=off; cap=1024
case "$model" in
  gpt-oss-120b | gpt-oss-20b) effort=low; offtag=on:low; cap=4096 ;;
  qwen3.8-27b | qwen3.6-27b) extra="--max-num-seqs 256" ;;
  gemma4-31b | qwen3-0.6b | qwen3-1.7b | qwen3-4b | qwen3-8b | qwen3-14b | qwen3-32b) ;;
  *) echo "unknown model $model" >&2; exit 1 ;;
esac
logs="$CALSB_SCRATCH/inspect-logs/${LOGROOT:-e99d}/$model"
for var in $(compgen -e | grep '^SLURM_' || true); do
  unset "$var"
done
command="export INSPECT_LOG_DIR=$(printf %q "$logs") MAX_TOKENS=$cap MAX_CONNECTIONS=128 OFF_TAG=$offtag${LIMIT:+ LIMIT=$LIMIT};"
command+=" cluster/e99d.sh $effort"
CALSB_VLLM_EXTRA_ARGS="$extra" setsid nohup "$here/submit.sh" "$model" --time "${TIME:-02:00:00}" --name "e99d-$model" \
  -- bash -c "$command" >"$out/$model.out" 2>&1 </dev/null &
echo "Queued $model. Output: $out/$model.out"
sleep 5
