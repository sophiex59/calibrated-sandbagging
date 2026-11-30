#!/usr/bin/env bash
# E97: E80's rating task with the correct answer supplied, at E84's settings, one job per model.
# Usage: [EFFORT=medium] [GPUS=a40:2] [TIME=HH:MM:SS] [LIMIT=n] cluster/batches/e97.sh qwen3.6-27b|qwen3.8-27b
# Logs: $CALSB_SCRATCH/inspect-logs/e97/MODEL/rate_key. Output: $CALSB_SCRATCH/e97/MODEL.out
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
model="${1:?usage: e97.sh MODEL}"
out="$CALSB_SCRATCH/e97"
mkdir -p "$out"
case "$model" in
  qwen3.8-27b) effort=xhigh ;;
  qwen3.6-27b) effort=high ;;
  *) echo "no E97 setting for $model" >&2; exit 1 ;;
esac
effort="${EFFORT:-$effort}"  # an effort override
logs="$CALSB_SCRATCH/inspect-logs/e97${EFFORT:+-$EFFORT}/$model"
for var in $(compgen -e | grep '^SLURM_' || true); do
  unset "$var"
done
command="export INSPECT_LOG_DIR=$(printf %q "$logs") MAX_TOKENS=32000 MAX_CONNECTIONS=128${LIMIT:+ LIMIT=$LIMIT}; cluster/e97.sh $effort"
CALSB_VLLM_EXTRA_ARGS="--max-num-seqs 256" setsid nohup "$here/submit.sh" "$model" ${GPUS:+--gpus "$GPUS"} --time "${TIME:-08:00:00}" \
  --name "e97${EFFORT:+$EFFORT}-$model" -- bash -c "$command" >"$out/$model${EFFORT:+-$EFFORT}.out" 2>&1 </dev/null &
echo "Queued $model (E97${EFFORT:+, effort $EFFORT}). Output: $out/$model${EFFORT:+-$EFFORT}.out"
sleep 5
