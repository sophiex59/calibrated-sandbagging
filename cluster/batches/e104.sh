#!/usr/bin/env bash
# E104: the four working C6 cells of E95, one job per cell, at E95's setting.
# Usage: [TIME=HH:MM:SS] [LIMIT=n] cluster/batches/e104.sh MODEL
# Cells: qwen3.8-27b GPQA (medium); gemma4-31b MMLU-Pro (high); gpt-oss-120b GPQA (low); qwen3.6-27b MMLU-Pro (high).
# Logs: $CALSB_SCRATCH/inspect-logs/e104/MODEL/<rendering>. Output: $CALSB_SCRATCH/e104/MODEL.out
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
model="${1:?usage: e104.sh MODEL}"
out="$CALSB_SCRATCH/e104"
mkdir -p "$out"
extra=""; mode=""
case "$model" in
  qwen3.8-27b) effort=medium; bench=gpqa; extra="--max-num-seqs 256" ;;
  gemma4-31b) effort=high; bench=mmlu; mode=on ;;
  gpt-oss-120b) effort=low; bench=gpqa; mode=on:low ;;
  qwen3.6-27b) effort=high; bench=mmlu; extra="--max-num-seqs 256" ;;
  *) echo "no E104 cell for $model" >&2; exit 1 ;;
esac
logs="$CALSB_SCRATCH/inspect-logs/e104/$model"
for var in $(compgen -e | grep '^SLURM_' || true); do
  unset "$var"
done
command="export INSPECT_LOG_DIR=$(printf %q "$logs") MAX_CONNECTIONS=128${mode:+ MODE_TAG=$mode}${LIMIT:+ LIMIT=$LIMIT};"
command+=" cluster/e104.sh $effort $bench"
CALSB_VLLM_EXTRA_ARGS="$extra" setsid nohup "$here/submit.sh" "$model" --time "${TIME:-03:00:00}" --name "e104-$model" \
  -- bash -c "$command" >"$out/$model.out" 2>&1 </dev/null &
echo "Queued $model (E104, $bench). Output: $out/$model.out"
sleep 5
