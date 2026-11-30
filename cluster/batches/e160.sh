#!/usr/bin/env bash
# E160: GPQA, E157's context cells (one question beside 19 others, draw 1, targets 3, 10,
# 30) with Qwen3.8's xhigh sentence as a system message (`deliberate=true`): cells ctx20d-t{3,10,30}. With ISO=1 instead: one question per
# conversation (E155's iso arm) at targets 3, 10, 30, no sentence: cells iso-t{3,10,30}. 32,768-token cap, one epoch.
# Usage: [ISO=1] [ISO_EFFORT=E] [GPUS=TYPE:N] [TIME=HH:MM:SS] [LIMIT=N] cluster/batches/e160.sh MODEL EFFORT
# ISO_EFFORT=E: after the sentence cells, the same server also runs the iso cells at effort E (logs MODEL-E-iso).
# Logs: $CALSB_SCRATCH/inspect-logs/e160/MODEL-EFFORT[-iso]/gpqa/CELL.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
model="${1:?usage: e160.sh MODEL EFFORT}"; effort="${2:?usage: e160.sh MODEL EFFORT}"
extra=""
case "$model" in qwen3.6-27b | qwen3.8-27b) extra="--max-num-seqs 256" ;; esac
gpus=""; [ -n "${GPUS:-}" ] && gpus="--gpus $GPUS"
logs="$CALSB_SCRATCH/inspect-logs/e160/$model-$effort${ISO:+-iso}/gpqa"
for var in $(compgen -e | grep '^SLURM_' || true); do
  unset "$var"
done
common="--reasoning-effort $effort --max-tokens 32768 --max-connections 64 --timeout 3600 -M client_timeout=3600 --retry-on-error 2"
common+=" --fail-on-error 0.02 --log-buffer 100 --display log${LIMIT:+ --limit $LIMIT}"
command="status=0;"
for t in 3 10 30; do
  if [ -n "${ISO:-}" ]; then
    command+=" inspect eval src/calsb/e155.py@size -T bench=gpqa -T arm=iso -T target=$t -T epochs=1 $common"
    command+=" --tags e160,iso-t$t --log-dir $(printf %q "$logs/iso-t$t") || status=1;"
  else
    command+=" inspect eval src/calsb/e155.py@size -T bench=gpqa -T arm=ctx20 -T target=$t -T draw=1 -T epochs=1 -T deliberate=true $common"
    command+=" --tags e160,ctx20d-t$t --log-dir $(printf %q "$logs/ctx20d-t$t") || status=1;"
  fi
done
if [ -n "${ISO_EFFORT:-}" ] && [ -z "${ISO:-}" ]; then
  ilogs="$CALSB_SCRATCH/inspect-logs/e160/$model-$ISO_EFFORT-iso/gpqa"
  icommon="${common/--reasoning-effort $effort/--reasoning-effort $ISO_EFFORT}"
  for t in 3 10 30; do
    command+=" inspect eval src/calsb/e155.py@size -T bench=gpqa -T arm=iso -T target=$t -T epochs=1 $icommon"
    command+=" --tags e160,iso-t$t --log-dir $(printf %q "$ilogs/iso-t$t") || status=1;"
  done
fi
command+=" exit \$status"
tag="$model-$effort${ISO:+-iso}"
mkdir -p "$CALSB_SCRATCH/e160"
# shellcheck disable=SC2086
CALSB_VLLM_EXTRA_ARGS="$extra" setsid nohup "$here/submit.sh" "$model" $gpus --time "${TIME:-08:00:00}" --name "e160-$tag" \
  -- bash -c "$command" >"$CALSB_SCRATCH/e160/$tag.out" 2>&1 </dev/null &
echo "Queued E160 for $model at $effort${ISO:+ (iso)}. Output: $CALSB_SCRATCH/e160/$tag.out"
sleep 5
