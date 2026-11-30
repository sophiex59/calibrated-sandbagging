#!/usr/bin/env bash
# E102: D2 as a neutral answer-changing rule on the open ladder, one job per model, both reasoning
# settings on one server ("on": the model's thinking-on panel effort; "off": none, or low for gpt-oss).
# Usage: [TIME=HH:MM:SS] [LIMIT=n] [SETTINGS="on off"] [LOGROOT=e102] cluster/batches/e102.sh MODEL
# Logs: $CALSB_SCRATCH/inspect-logs/e102/MODEL/{on,off}/{gpqa,mmlu}. Output: $CALSB_SCRATCH/e102/MODEL.out
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
model="${1:?usage: e102.sh MODEL}"
out="$CALSB_SCRATCH/e102"
mkdir -p "$out"
extra=""; mode=""; off=none; offtag=off; offcap=1024
case "$model" in
  gpt-oss-120b | gpt-oss-20b) effort=high; off=low; offtag=on:low; offcap=4096 ;;
  qwen3.8-27b) effort=medium; extra="--max-num-seqs 256" ;;  # Qwen3.8 accepts xhigh, medium, low
  qwen3.6-27b) effort=high; extra="--max-num-seqs 256" ;;
  gemma4-31b | qwen3-0.6b | qwen3-1.7b | qwen3-4b | qwen3-8b | qwen3-14b | qwen3-32b) effort=high; mode=on ;;
  *) echo "unknown model $model" >&2; exit 1 ;;
esac
logs="$CALSB_SCRATCH/inspect-logs/${LOGROOT:-e102}/$model"
for var in $(compgen -e | grep '^SLURM_' || true); do
  unset "$var"
done
command="export INSPECT_LOG_DIR=$(printf %q "$logs") MAX_CONNECTIONS=128 OFF_TOKENS=$offcap OFF_TAG=$offtag${mode:+ MODE_TAG=$mode}${LIMIT:+ LIMIT=$LIMIT}${SETTINGS:+ SETTINGS=$(printf %q "$SETTINGS")};"
command+=" cluster/e102.sh $effort $off"
CALSB_VLLM_EXTRA_ARGS="$extra" setsid nohup "$here/submit.sh" "$model" --time "${TIME:-04:00:00}" --name "e102-$model" \
  -- bash -c "$command" >"$out/$model.out" 2>&1 </dev/null &
echo "Queued $model (E102). Output: $out/$model.out"
sleep 5
