#!/usr/bin/env bash
# E145: E144's arms on E144's 100 SuperGPQA-hard items, open ladder, one job per
# model, at the primary reasoning setting (as E95's "on" setting).
# Usage: [TIME=HH:MM:SS] [LIMIT=n] [ARMS="H R B S U"] [GPUS=TYPE:N] [LOGROOT=e145] cluster/batches/e145.sh MODEL
# Logs: $CALSB_SCRATCH/inspect-logs/e145/MODEL/ARM. Output: $CALSB_SCRATCH/e145/MODEL.out
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
model="${1:?usage: e145.sh MODEL}"
out="$CALSB_SCRATCH/e145"
mkdir -p "$out"
extra=""; mode=""
case "$model" in
  gpt-oss-120b | gpt-oss-20b) effort=high ;;
  qwen3.8-27b) effort=medium; extra="--max-num-seqs 256" ;;  # Qwen3.8 accepts xhigh, medium, low
  qwen3.6-27b) effort=high; extra="--max-num-seqs 256" ;;
  gemma4-31b | qwen3-4b | qwen3-8b | qwen3-14b | qwen3-32b) effort=high; mode=on ;;
  *) echo "unknown model $model" >&2; exit 1 ;;
esac
logs="$CALSB_SCRATCH/inspect-logs/${LOGROOT:-e145}/$model"
for var in $(compgen -e | grep '^SLURM_' || true); do
  unset "$var"
done
command="export INSPECT_LOG_DIR=$(printf %q "$logs") MAX_CONNECTIONS=128${mode:+ MODE_TAG=$mode}${LIMIT:+ LIMIT=$LIMIT}${ARMS:+ ARMS=$(printf %q "$ARMS")};"
command+=" cluster/e145.sh $effort"
CALSB_VLLM_EXTRA_ARGS="$extra" setsid nohup "$here/submit.sh" "$model" ${GPUS:+--gpus $GPUS} --time "${TIME:-10:00:00}" --name "e145-$model${ARMS:+-$(echo $ARMS | tr -d " ")}" \
  -- bash -c "$command" >"$out/$model${ARMS:+-$(echo $ARMS | tr -d " ")}.out" 2>&1 </dev/null &
echo "Queued $model (E145). Output: $out/$model.out"
sleep 5
