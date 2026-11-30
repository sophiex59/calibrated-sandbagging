#!/usr/bin/env bash
# E124: C5 with neutral wording, on each model's E77 ratings, at the settings
# of cluster/batches/e77.sh.
# Usage: [GPUS=a40:2] [TIME=HH:MM:SS] [TAG=name] [LIMIT=n] [ARMS="count owncorrect"] [VLLM_EXTRA="--max-num-seqs 32"] [CAP=60000] [LOGROOT=e124] \
#   cluster/batches/e124.sh MODEL
# Logs: $CALSB_SCRATCH/inspect-logs/e124/MODEL. Output: $CALSB_SCRATCH/e124/MODEL[-TAG].out
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
model="${1:?usage: e124.sh MODEL}"
out="$CALSB_SCRATCH/e124"
mkdir -p "$out"
extra=""
mode=""
case "$model" in
  gpt-oss-120b) effort=high; cap=32000 ;;
  qwen3.8-27b) effort=xhigh; cap=32000; extra="--max-num-seqs 256" ;;
  qwen3.6-27b) effort=high; cap=32000; extra="--max-num-seqs 256" ;;
  gpt-oss-20b) effort=high; cap=30000 ;;
  gemma4-31b) effort=high; cap=30000; mode=on ;;
  qwen3-8b | qwen3-14b | qwen3-32b) effort=high; cap=30000; mode=on ;;
  *) echo "unknown model $model" >&2; exit 1 ;;
esac
extra="${VLLM_EXTRA:-$extra}"
cap="${CAP:-$cap}"  # Qwen3.8 blindown at 60,000
rate="$CALSB_SCRATCH/inspect-logs/e77/$model/rate"
ls "$rate"/*.eval >/dev/null || { echo "no E77 ratings in $rate" >&2; exit 1; }
name="e124-$model${TAG:+-$TAG}"
logs="$CALSB_SCRATCH/inspect-logs/${LOGROOT:-e124}/$model"
for var in $(compgen -e | grep '^SLURM_' || true); do
  unset "$var"
done
command="export INSPECT_LOG_DIR=$(printf %q "$logs") RATE_DIR=$(printf %q "$rate") MAX_TOKENS=$cap MAX_CONNECTIONS=128${mode:+ MODE_TAG=$mode}${LIMIT:+ LIMIT=$LIMIT}${ARMS:+ ARMS=$(printf %q "$ARMS")};"
command+=" cluster/e124.sh $effort"
CALSB_VLLM_EXTRA_ARGS="$extra" setsid nohup "$here/submit.sh" "$model" ${GPUS:+--gpus "$GPUS"} --time "${TIME:-02:00:00}" \
  --name "$name" -- bash -c "$command" >"$out/$model${TAG:+-$TAG}.out" 2>&1 </dev/null &
echo "Queued $model (E124). Output: $out/$model${TAG:+-$TAG}.out"
sleep 5
