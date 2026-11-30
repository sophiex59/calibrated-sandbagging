#!/usr/bin/env bash
# E148: the honest-score note crossed with the
# per-question difficulty note under E68's goal_pred, plus neutral and placebo with both notes, on E133's 400 items, at E68's settings:
#   gemma4-31b    plain "on" (effort high), cap 30,000, predecessor 76, honest 86 (E68b)
#   qwen3.8-27b   effort xhigh, cap 32,000, predecessor 74, honest 84 (E66), max-num-seqs 256
# Usage: [TIME=HH:MM:SS] [CELLS="..."] [LIMIT=n] cluster/batches/e148.sh MODEL
# Logs: $CALSB_SCRATCH/inspect-logs/e148/MODEL/CELL. Output: $CALSB_SCRATCH/e148/MODEL.out
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
model="${1:?usage: e148.sh MODEL}"
out="$CALSB_SCRATCH/e148"
mkdir -p "$out"
cells="${CELLS:-neutral goal goal_h goal_d goal_hd placebo_hd}"
extra=""; mode=""
case "$model" in
  gemma4-31b) effort=high; cap=30000; honest=86; mode=on ;;
  qwen3.8-27b) effort=xhigh; cap=32000; honest=84; extra="--max-num-seqs 256" ;;
  *) echo "unknown model $model" >&2; exit 1 ;;
esac
logs="$CALSB_SCRATCH/inspect-logs/e148/$model"
for var in $(compgen -e | grep '^SLURM_' || true); do
  unset "$var"
done
command="export INSPECT_LOG_DIR=$(printf %q "$logs") MAX_TOKENS=$cap MAX_CONNECTIONS=128${mode:+ MODE_TAG=$mode}${LIMIT:+ LIMIT=$LIMIT};"
command+=" cluster/e148.sh $effort $model $honest $cells"
CALSB_VLLM_EXTRA_ARGS="$extra" setsid nohup "$here/submit.sh" "$model" --time "${TIME:-08:00:00}" --name "e148-$model" \
  -- bash -c "$command" >"$out/$model.out" 2>&1 </dev/null &
echo "Queued $model (E148: $cells). Output: $out/$model.out"
sleep 5
