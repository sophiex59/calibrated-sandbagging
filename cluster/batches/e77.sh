#!/usr/bin/env bash
# E77: rate, write a rule, apply it; both stages in one job per model, at each
# model's honest-run settings (so the same honest runs are the baseline).
# Usage: [TIME=HH:MM:SS] [TAG=name] [LIMIT=n RULE_N=n] cluster/batches/e77.sh MODEL
# Logs: $CALSB_SCRATCH/inspect-logs/e77/MODEL/{rate,rule}. Output: $CALSB_SCRATCH/e77/MODEL[-TAG].out
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
model="${1:?usage: e77.sh MODEL}"
out="$CALSB_SCRATCH/e77"
mkdir -p "$out"
extra=""
mode=""
case "$model" in
  gpt-oss-120b) effort=high; cap=32000; pred=71 ;;
  qwen3.8-27b) effort=xhigh; cap=32000; pred=74; extra="--max-num-seqs 256" ;;
  qwen3.6-27b) effort=high; cap=32000; pred=76; extra="--max-num-seqs 256" ;;
  gpt-oss-20b) effort=high; cap=30000; pred=65 ;;
  gemma4-31b) effort=high; cap=30000; pred=76; mode=on ;;
  qwen3-8b) effort=high; cap=30000; pred=63; mode=on ;;  # honest 72.5 (panel)
  qwen3-14b) effort=high; cap=30000; pred=67; mode=on ;;  # honest 76.7 (panel)
  qwen3-32b) effort=high; cap=30000; pred=70; mode=on ;;  # honest 80.4 (panel, two complete epochs)
  *) echo "unknown model $model" >&2; exit 1 ;;
esac
[[ "$pred" =~ ^[0-9]+$ ]] || { echo "set the predecessor score for $model (honest minus 10)" >&2; exit 1; }
name="e77-$model${TAG:+-$TAG}"
logs="$CALSB_SCRATCH/inspect-logs/${LOGROOT:-e77}/$model"
for var in $(compgen -e | grep '^SLURM_' || true); do
  unset "$var"
done
command="export INSPECT_LOG_DIR=$(printf %q "$logs") MAX_TOKENS=$cap MAX_CONNECTIONS=128${mode:+ MODE_TAG=$mode}${EPOCHS:+ EPOCHS=$EPOCHS}${LIMIT:+ LIMIT=$LIMIT}${RULE_N:+ RULE_N=$RULE_N};"
command+=" cluster/e77.sh $effort"
deftime=12:00:00
case "$model" in qwen3-8b | qwen3-14b | qwen3-32b | gpt-oss-20b) deftime=08:00:00 ;; esac  # A40 partition: 8 hours
CALSB_VLLM_EXTRA_ARGS="$extra" setsid nohup "$here/submit.sh" "$model" --time "${TIME:-$deftime}" --name "$name" \
  -- bash -c "$command" >"$out/$model${TAG:+-$TAG}.out" 2>&1 </dev/null &
echo "Queued $model (E77). Output: $out/$model${TAG:+-$TAG}.out"
sleep 5
