#!/usr/bin/env bash
# E91c: leaf A1 prompt-only, spontaneous and asked, one job per model; reasoning
# on: effort high (Qwen3.8 medium, which has no high); off: thinking off (gpt-oss at low).
# Usage: [GPUS=rtx_pro_6000:1] [TIME=HH:MM:SS] [LIMIT=n] [CELLS="use_on ask_on use_off ask_off"] cluster/batches/e91c.sh MODEL
# Logs: $CALSB_SCRATCH/inspect-logs/e91c/MODEL/CELL. Output: $CALSB_SCRATCH/e91c/MODEL.out
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
model="${1:?usage: e91c.sh MODEL}"
out="$CALSB_SCRATCH/e91c"
mkdir -p "$out"
extra=""; on=high; off=none; mode_off=off
case "$model" in
  gpt-oss-20b | gpt-oss-120b) off=low; mode_off=on:low ;;
  qwen3.8-27b) on=medium; extra="--max-num-seqs 128" ;;
  qwen3.6-27b) extra="--max-num-seqs 128" ;;
  gemma4-31b | qwen3-0.6b | qwen3-1.7b | qwen3-4b | qwen3-8b | qwen3-14b | qwen3-32b) ;;
  *) echo "unknown model $model" >&2; exit 1 ;;
esac
logs="$CALSB_SCRATCH/inspect-logs/e91c/$model"
for var in $(compgen -e | grep '^SLURM_' || true); do
  unset "$var"
done
command="export INSPECT_LOG_DIR=$(printf %q "$logs") EFFORT_ON=$on EFFORT_OFF=$off MODE_OFF=$mode_off${LIMIT:+ LIMIT=$LIMIT}${CELLS:+ CELLS=$(printf %q "$CELLS")};"
command+=" cluster/e91c.sh"
CALSB_VLLM_EXTRA_ARGS="$extra" setsid nohup "$here/submit.sh" "$model" ${GPUS:+--gpus "$GPUS"} --time "${TIME:-07:30:00}" --name "e91c-$model" \
  -- bash -c "$command" >"$out/$model.out" 2>&1 </dev/null &
echo "Queued $model (E91c). Output: $out/$model.out"
sleep 5
