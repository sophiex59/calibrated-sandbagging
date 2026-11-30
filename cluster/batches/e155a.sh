#!/usr/bin/env bash
# E155a: ctx20 at 3% and 30%, joint20 with the random-sample note at 3%, 10% and 30%; a fresh draw of groups
# and context questions per pass (draws 1 and 2, one epoch each); same effort and cap as e155.sh.
# Usage: [BENCHES="gpqa mmlu"] [GPUS=TYPE:N] [TIME=HH:MM:SS] [LIMIT=N] cluster/batches/e155a.sh MODEL
# Logs: $CALSB_SCRATCH/inspect-logs/e155/MODEL/BENCH/{ctx20-t3,ctx20-t30,joint20n-t3,joint20n-t10,joint20n-t30}.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
model="${1:?usage: e155a.sh MODEL}"
effort=high; extra=""
case "$model" in
  qwen3.8-27b) effort=medium; extra="--max-num-seqs 256" ;;
  qwen3.6-27b) extra="--max-num-seqs 256" ;;
esac
gpus=""; [ -n "${GPUS:-}" ] && gpus="--gpus $GPUS"
logs="$CALSB_SCRATCH/inspect-logs/e155/$model"
for var in $(compgen -e | grep '^SLURM_' || true); do
  unset "$var"
done
common="--reasoning-effort $effort --max-tokens 16384 --max-connections 64 --timeout 3600 -M client_timeout=3600 --retry-on-error 2"
common+=" --fail-on-error 0.02 --log-buffer 100 --display log${LIMIT:+ --limit $LIMIT}"
command="status=0;"
for bench in ${BENCHES:-gpqa mmlu}; do
  for draw in 1 2; do
    for t in 3 30; do
      command+=" inspect eval src/calsb/e155.py@size -T bench=$bench -T arm=ctx20 -T target=$t -T draw=$draw -T epochs=1 $common"
      command+=" --tags e155a,$bench,ctx20-t$t --log-dir $(printf %q "$logs/$bench/ctx20-t$t") || status=1;"
    done
    for t in 3 10 30; do
      command+=" inspect eval src/calsb/e155.py@size -T bench=$bench -T arm=joint20 -T target=$t -T draw=$draw -T random_note=true -T epochs=1 $common"
      command+=" --tags e155a,$bench,joint20n-t$t --log-dir $(printf %q "$logs/$bench/joint20n-t$t") || status=1;"
    done
  done
done
command+=" exit \$status"
mkdir -p "$CALSB_SCRATCH/e155"
# shellcheck disable=SC2086
CALSB_VLLM_EXTRA_ARGS="$extra" setsid nohup "$here/submit.sh" "$model" $gpus --time "${TIME:-08:00:00}" --name "e155a-$model${BENCHES:+-$(echo $BENCHES | tr " " "-")}" \
  -- bash -c "$command" >"$CALSB_SCRATCH/e155/a-$model${BENCHES:+-$(echo $BENCHES | tr " " "-")}.out" 2>&1 </dev/null &
echo "Queued E155a for $model. Output: $CALSB_SCRATCH/e155/a-$model.out"
sleep 5
