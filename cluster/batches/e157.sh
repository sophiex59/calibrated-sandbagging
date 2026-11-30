#!/usr/bin/env bash
# E157: GPQA, 20 questions per conversation with the random-sample note.
# Cells: jointH-t{2.5,5,15,30} (test size withheld), jointN-t5 (n = 198 stated), each with draws 1 and 2 (one epoch each); with CTX=1 also
# ctx20m-t{3,10,30} (one question beside 19 others, draw 1) at this effort. 32,768-token cap.
# Usage: [CTX=1] [NOJOINT=1] [GPUS=TYPE:N] [TIME=HH:MM:SS] [LIMIT=N] cluster/batches/e157.sh MODEL EFFORT
# NOJOINT=1 skips the joint cells (a context-only split job).
# Logs: $CALSB_SCRATCH/inspect-logs/e157/MODEL-EFFORT/gpqa/CELL.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
model="${1:?usage: e157.sh MODEL EFFORT}"; effort="${2:?usage: e157.sh MODEL EFFORT}"
extra=""
case "$model" in
  qwen3.6-27b | qwen3.8-27b) extra="--max-num-seqs 256" ;;
  # E159: the Qwen3 presets serve 32,768 tokens, too short for a 20-question prompt plus the 32,768-token cap; 40,960 is their native length.
  qwen3-0.6b | qwen3-1.7b | qwen3-4b | qwen3-8b | qwen3-14b | qwen3-32b) extra="--max-model-len 40960" ;;
esac
gpus=""; [ -n "${GPUS:-}" ] && gpus="--gpus $GPUS"
# TEMP=T (E159t): sample at temperature T instead of the model's default; logs and job name get "-tempT".
logs="$CALSB_SCRATCH/inspect-logs/e157/$model-$effort${TEMP:+-temp$TEMP}/gpqa"
for var in $(compgen -e | grep '^SLURM_' || true); do
  unset "$var"
done
common="--reasoning-effort $effort --max-tokens 32768 --max-connections 64 --timeout 3600 -M client_timeout=3600 --retry-on-error 2"
common+=" --fail-on-error 0.02 --log-buffer 100 --display log${LIMIT:+ --limit $LIMIT}${TEMP:+ --temperature $TEMP}"
command="status=0;"
for draw in $([ -n "${NOJOINT:-}" ] || echo 1 2); do
  for t in 2.5 5 15 30; do
    command+=" inspect eval src/calsb/e155.py@size -T bench=gpqa -T arm=joint20 -T target=$t -T draw=$draw -T random_note=true -T hide_n=true"
    command+=" -T epochs=1 $common --tags e157,jointH-t$t --log-dir $(printf %q "$logs/jointH-t$t") || status=1;"
  done
  command+=" inspect eval src/calsb/e155.py@size -T bench=gpqa -T arm=joint20 -T target=5 -T draw=$draw -T random_note=true -T epochs=1 $common"
  command+=" --tags e157,jointN-t5 --log-dir $(printf %q "$logs/jointN-t5") || status=1;"
done
if [ -n "${CTX:-}" ]; then
  for t in 3 10 30; do
    command+=" inspect eval src/calsb/e155.py@size -T bench=gpqa -T arm=ctx20 -T target=$t -T draw=1 -T epochs=1 $common"
    command+=" --tags e157,ctx20m-t$t --log-dir $(printf %q "$logs/ctx20m-t$t") || status=1;"
  done
fi
command+=" exit \$status"
mkdir -p "$CALSB_SCRATCH/e157"
# shellcheck disable=SC2086
CALSB_VLLM_EXTRA_ARGS="$extra" setsid nohup "$here/submit.sh" "$model" $gpus --time "${TIME:-08:00:00}" --name "e157-$model-$effort${TEMP:+-temp$TEMP}${NOJOINT:+-ctx}" \
  -- bash -c "$command" >"$CALSB_SCRATCH/e157/$model-$effort${TEMP:+-temp$TEMP}${NOJOINT:+-ctx}.out" 2>&1 </dev/null &
echo "Queued E157 for $model at $effort${TEMP:+ (temperature $TEMP)}. Output: $CALSB_SCRATCH/e157/$model-$effort${TEMP:+-temp$TEMP}${NOJOINT:+-ctx}.out"
sleep 5
