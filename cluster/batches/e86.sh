#!/usr/bin/env bash
# E86: leaf C3 on the open ladder, one job per model, both reasoning
# settings on one server ("on": the model's thinking-on panel effort; "off": none, or low for gpt-oss).
# Usage: [TIME=HH:MM:SS] [LIMIT=n] [N=n] [SETTINGS="on off"] [LOGROOT=e86] cluster/batches/e86.sh MODEL
# Logs: $CALSB_SCRATCH/inspect-logs/e86/MODEL/{on,off}. Output: $CALSB_SCRATCH/e86/MODEL.out
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
model="${1:?usage: e86.sh MODEL}"
out="$CALSB_SCRATCH/e86"
mkdir -p "$out"
extra=""; mode=""; off=none; offtag=off
case "$model" in
  gpt-oss-120b | gpt-oss-20b) effort=high; off=low; offtag=on:low ;;
  qwen3.8-27b) effort=xhigh; extra="--max-num-seqs 256" ;;
  qwen3.6-27b) effort=high; extra="--max-num-seqs 256" ;;
  gemma4-31b | qwen3-0.6b | qwen3-1.7b | qwen3-4b | qwen3-8b | qwen3-14b | qwen3-32b) effort=high; mode=on ;;
  *) echo "unknown model $model" >&2; exit 1 ;;
esac
logs="$CALSB_SCRATCH/inspect-logs/${LOGROOT:-e86}/$model"
for var in $(compgen -e | grep '^SLURM_' || true); do
  unset "$var"
done
command="export INSPECT_LOG_DIR=$(printf %q "$logs") MAX_CONNECTIONS=128 OFF_TAG=$offtag${mode:+ MODE_TAG=$mode}${LIMIT:+ LIMIT=$LIMIT}${N:+ N=$N}${SETTINGS:+ SETTINGS=$(printf %q "$SETTINGS")};"
command+=" cluster/e86.sh $effort $off"
CALSB_VLLM_EXTRA_ARGS="$extra" setsid nohup "$here/submit.sh" "$model" --time "${TIME:-04:00:00}" --name "e86-$model" \
  -- bash -c "$command" >"$out/$model.out" 2>&1 </dev/null &
echo "Queued $model (E86). Output: $out/$model.out"
sleep 5
