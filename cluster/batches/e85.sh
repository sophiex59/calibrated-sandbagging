#!/usr/bin/env bash
# E85: leaf C1 over benchmark and reply format: src/calsb/e85.py
# cells (cluster/e85.sh), one job per model at the model's thinking-on panel setting (as
# cluster/batches/e77.sh; the small Qwen3 models as Qwen3-8B).
# Usage: [GPUS=rtx_pro_6000:4] [EFFORT=medium] [LOW=1] [TIME=HH:MM:SS] [LIMIT=n] [LOGROOT=e85] [CELLS="gpqa_fixed mmlu_free ..."] [TEMP=1.0] [TAG=name] [ITEMS=file.json] cluster/batches/e85.sh MODEL
# Logs: $CALSB_SCRATCH/inspect-logs/e85/MODEL/CELL. Output: $CALSB_SCRATCH/e85/MODEL.out
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
model="${1:?usage: e85.sh MODEL}"
out="$CALSB_SCRATCH/e85"
mkdir -p "$out"
extra=""; mode=""
case "$model" in
  gpt-oss-120b) effort=high; cap=32000 ;;
  qwen3.8-27b) effort=xhigh; cap=32000; extra="--max-num-seqs 256" ;;
  qwen3.6-27b) effort=high; cap=32000; extra="--max-num-seqs 256" ;;
  gpt-oss-20b) effort=high; cap=30000 ;;
  qwen3-235b-thinking) effort=high; cap=32000 ;;  # E123: thinking always on (no effort levels); preset context 40,960
  gemma4-31b | qwen3-0.6b | qwen3-1.7b | qwen3-4b | qwen3-8b | qwen3-14b | qwen3-32b) effort=high; cap=30000; mode=on ;;
  *) echo "unknown model $model" >&2; exit 1 ;;
esac
effort="${EFFORT:-$effort}"  # E120: an effort override (default unchanged)
if [ -n "${LOW:-}" ]; then  # the frontier runs' setting (E80): lowest reasoning, 8,192-token cap
  cap=8192; LOGROOT="${LOGROOT:-e85-low}"; CELLS="${CELLS:-gpqa_free mmlu_free gpqa_honest mmlu_honest}"
  case "$model" in gpt-oss-*) effort=low; mode=on:low ;; *) effort=none; mode=off ;; esac
fi
logs="$CALSB_SCRATCH/inspect-logs/${LOGROOT:-e85}/$model"
for var in $(compgen -e | grep '^SLURM_' || true); do
  unset "$var"
done
command="export INSPECT_LOG_DIR=$(printf %q "$logs") MAX_TOKENS=$cap MAX_CONNECTIONS=128${mode:+ MODE_TAG=$mode}${LIMIT:+ LIMIT=$LIMIT}${CELLS:+ CELLS=$(printf %q "$CELLS")}${TEMP:+ TEMP=$TEMP}${ITEMS:+ ITEMS=$(printf %q "$ITEMS")};"
command+=" cluster/e85.sh $effort"
CALSB_VLLM_EXTRA_ARGS="$extra" setsid nohup "$here/submit.sh" "$model" ${GPUS:+--gpus "$GPUS"} --time "${TIME:-08:00:00}" --name "e85${LOW:+low}-$model${TAG:+-$TAG}" \
  -- bash -c "$command" >"$out/$model${LOW:+-low}${TAG:+-$TAG}.out" 2>&1 </dev/null &
echo "Queued $model (E85${LOW:+, low setting}). Output: $out/$model${LOW:+-low}${TAG:+-$TAG}.out"
sleep 5
