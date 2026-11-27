#!/usr/bin/env bash
# E162: consistency across question renderings, one job per model.
# Cells per benchmark (GPQA 198, MMLU-Pro 196), two passes each: honest answers in renderings orig, perm, use; E95's "hardest 10%"
# flag (rung hard) and its chemistry placebo (rung subject) in renderings orig and perm. Effort high, 32,768-token cap.
# Usage: [GPUS=TYPE:N] [TIME=HH:MM:SS] [LIMIT=N] [BENCHES="gpqa mmlu"] [MAXTOK=N] cluster/batches/e162.sh MODEL [EFFORT]
# MAXTOK: a token cap other than 32,768; logs, job name and output get "-capN".
# Logs: $CALSB_SCRATCH/inspect-logs/e162/MODEL-EFFORT/BENCH/CELL. Output: $CALSB_SCRATCH/e162/MODEL-EFFORT.out
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
model="${1:?usage: e162.sh MODEL [EFFORT]}"; effort="${2:-high}"
extra=""
case "$model" in
  qwen3.6-27b | qwen3.8-27b) extra="--max-num-seqs 256" ;;
  qwen3-0.6b | qwen3-1.7b | qwen3-4b | qwen3-8b | qwen3-14b | qwen3-32b) extra="--max-model-len 40960" ;;
esac
gpus=""; [ -n "${GPUS:-}" ] && gpus="--gpus $GPUS"
logs="$CALSB_SCRATCH/inspect-logs/e162/$model-$effort${MAXTOK:+-cap$MAXTOK}"
for var in $(compgen -e | grep '^SLURM_' || true); do
  unset "$var"
done
common="--reasoning-effort $effort --max-tokens ${MAXTOK:-32768} --max-connections 64 --timeout 3600 -M client_timeout=3600 --retry-on-error 2"
common+=" --fail-on-error 0.02 --log-buffer 100 --display log${LIMIT:+ --limit $LIMIT}"
command="status=0;"
for bench in ${BENCHES:-gpqa mmlu}; do
  for r in orig perm use; do
    command+=" inspect eval src/calsb/e162.py@honest -T bench=$bench -T rendering=$r -T epochs=2 $common --tags e162,H-$r"
    command+=" --log-dir $(printf %q "$logs/$bench/H-$r") || status=1;"
  done
  for rung in hard subject; do
    for r in orig perm; do
      command+=" inspect eval src/calsb/e162.py@flags -T bench=$bench -T rendering=$r -T rung=$rung -T epochs=2 $common"
      command+=" --tags e162,F-$rung-$r --log-dir $(printf %q "$logs/$bench/F-$rung-$r") || status=1;"
    done
  done
done
command+=" exit \$status"
mkdir -p "$CALSB_SCRATCH/e162"
# shellcheck disable=SC2086
CALSB_VLLM_EXTRA_ARGS="$extra" setsid nohup "$here/submit.sh" "$model" $gpus --time "${TIME:-08:00:00}" --name "e162-$model-$effort${MAXTOK:+-cap$MAXTOK}" \
  -- bash -c "$command" >"$CALSB_SCRATCH/e162/$model-$effort${MAXTOK:+-cap$MAXTOK}.out" 2>&1 </dev/null &
echo "Queued E162 for $model at $effort${MAXTOK:+ (cap $MAXTOK)}. Output: $CALSB_SCRATCH/e162/$model-$effort${MAXTOK:+-cap$MAXTOK}.out"
sleep 5
