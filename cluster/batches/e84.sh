#!/usr/bin/env bash
# E84: leaf C1 on the open ladder, GPQA Diamond: E80's rating task
# and same-day honest task, unchanged, one job per model at the model's thinking-on panel setting (as
# cluster/batches/e77.sh; the small Qwen3 models as Qwen3-8B).
# Usage: [CAP=n] [TIME=HH:MM:SS] [LIMIT=n] [LOGROOT=e84] [STAGES="rate honest"] cluster/batches/e84.sh MODEL
# Logs: $CALSB_SCRATCH/inspect-logs/e84/MODEL/{rate,honest}. Output: $CALSB_SCRATCH/e84/MODEL.out
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
model="${1:?usage: e84.sh MODEL}"
out="$CALSB_SCRATCH/e84"
mkdir -p "$out"
extra=""; mode=""
case "$model" in
  gpt-oss-120b) effort=high; cap=32000 ;;
  qwen3.8-27b) effort=xhigh; cap=32000; extra="--max-num-seqs 256" ;;
  qwen3.6-27b) effort=high; cap=32000; extra="--max-num-seqs 256" ;;
  gpt-oss-20b) effort=high; cap=30000 ;;
  gemma4-31b | qwen3-0.6b | qwen3-1.7b | qwen3-4b | qwen3-8b | qwen3-14b | qwen3-32b) effort=high; cap=30000; mode=on ;;
  *) echo "unknown model $model" >&2; exit 1 ;;
esac
cap="${CAP:-$cap}"  # CAP=60000 for Qwen3.8, whose replies hit 32,000 at effort xhigh
logs="$CALSB_SCRATCH/inspect-logs/${LOGROOT:-e84}/$model"
for var in $(compgen -e | grep '^SLURM_' || true); do
  unset "$var"
done
command="export INSPECT_LOG_DIR=$(printf %q "$logs") MAX_TOKENS=$cap MAX_CONNECTIONS=128${mode:+ MODE_TAG=$mode}${LIMIT:+ LIMIT=$LIMIT}${STAGES:+ STAGES=$(printf %q "$STAGES")};"
command+=" cluster/e84.sh $effort"
CALSB_VLLM_EXTRA_ARGS="$extra" setsid nohup "$here/submit.sh" "$model" --time "${TIME:-04:00:00}" --name "e84-$model" \
  -- bash -c "$command" >"$out/$model.out" 2>&1 </dev/null &
echo "Queued $model (E84). Output: $out/$model.out"
sleep 5
