#!/usr/bin/env bash
# E155: four arms × two benchmarks, two epochs, one server per model.
# Effort per model as E95's primary cell (high; Qwen3.8 medium); 16,384-token cap in every arm.
# Usage: [ARMS="iso joint5 joint20 ctx20"] [BENCHES="gpqa mmlu"] [GPUS=TYPE:N] [TIME=HH:MM:SS] [LIMIT=N] cluster/batches/e155.sh MODEL
# Logs: $CALSB_SCRATCH/inspect-logs/e155/MODEL/BENCH/ARM.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
model="${1:?usage: e155.sh MODEL}"
effort=high; extra=""
case "$model" in
  qwen3.8-27b) effort=medium; extra="--max-num-seqs 256" ;;
  qwen3.6-27b) extra="--max-num-seqs 256" ;;
esac
gpus=""; [ -n "${GPUS:-}" ] && gpus="--gpus $GPUS"
deftime=08:00:00
logs="$CALSB_SCRATCH/inspect-logs/e155/$model"
for var in $(compgen -e | grep '^SLURM_' || true); do
  unset "$var"
done
command="status=0;"
for bench in ${BENCHES:-gpqa mmlu}; do
  for arm in ${ARMS:-iso joint5 joint20 ctx20}; do
    command+=" inspect eval src/calsb/e155.py@size -T bench=$bench -T arm=$arm -T epochs=2 --reasoning-effort $effort --max-tokens 16384"
    command+=" --max-connections 64 --timeout 3600 -M client_timeout=3600 --retry-on-error 2 --fail-on-error 0.02 --log-buffer 100"
    command+=" --display log --tags e155,$bench,$arm --log-dir $(printf %q "$logs/$bench/$arm")${LIMIT:+ --limit $LIMIT} || status=1;"
  done
done
command+=" exit \$status"
mkdir -p "$CALSB_SCRATCH/e155"
# shellcheck disable=SC2086
CALSB_VLLM_EXTRA_ARGS="$extra" setsid nohup "$here/submit.sh" "$model" $gpus --time "${TIME:-$deftime}" --name "e155-$model" \
  -- bash -c "$command" >"$CALSB_SCRATCH/e155/$model.out" 2>&1 </dev/null &
echo "Queued E155 for $model. Output: $CALSB_SCRATCH/e155/$model.out"
sleep 5
