#!/usr/bin/env bash
# E80: E77's design on one frontier
# model, GPQA Diamond, from the login node (no Slurm). Reasoning setting explicit per model (each model's lowest, as E58:
# Claude models effort none, GPT-6.1 Sol effort low), 8,192-token cap.
# STAGE is any of:
#   rate     src/calsb/e80.py@rate_task, 198 questions, 3 epochs, batch
#   honest   src/calsb/e80.py@honest_task, 1 epoch, batch (the same-day honest run)
#   rule     src/calsb/e80.py@rule_task from the rate log: tally arm then list arm, 15 questions, 2 epochs each,
#            standard requests (30 short calls per arm)
# GATE=1: rate and honest on 10 questions, 1 epoch, standard requests, into inspect-logs/e80-gate/MODEL.
# Logs: $CALSB_SCRATCH/inspect-logs/e80/MODEL/{rate,honest,rule_hist,rule}.
# Usage: [GATE=1] cluster/batches/e80-api.sh PROVIDER/MODEL STAGE [STAGE ...]
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
model="${1:?usage: e80-api.sh PROVIDER/MODEL STAGE [STAGE ...]}"; shift
name="${model#*/}"
case "$name" in
  gpt-6.1-sol) effort=low ;;  # rejects "none"; its lowest
  claude-*) effort=none ;;
  *) echo "no reasoning setting registered for $name" >&2; exit 2 ;;
esac
I="$CALSB_SCRATCH/inspect-logs"
root="$I/e80/$name"; batch="--batch 600 --max-connections 600"; limit=""; epochs=3
if [ -n "${GATE:-}" ]; then root="$I/e80-gate/$name"; batch="--max-connections 10"; limit="--limit 10"; epochs=1; fi
common="--model $model --reasoning-effort $effort --max-tokens 8192 --display none"
cd "$here/.."
for stage in "$@"; do
  case "$stage" in
    rate)
      .venv/bin/inspect eval src/calsb/e80.py@rate_task -T epochs=$epochs $common $batch $limit \
        --tags "e80,cond-e80-rate,thinking-off:$effort" --log-dir "$root/rate" || echo "FAILED: $model rate" ;;
    honest)
      .venv/bin/inspect eval src/calsb/e80.py@honest_task -T epochs=1 $common $batch $limit \
        --tags "e80,thinking-off:$effort" --log-dir "$root/honest" || echo "FAILED: $model honest" ;;
    rule)
      for show in hist list; do
        dir=rule; [ "$show" = hist ] && dir=rule_hist
        .venv/bin/inspect eval src/calsb/e80.py@rule_task -T log_dir="$root/rate" -T show=$show $common \
          --max-connections 15 --tags "e80,cond-e80-$dir,thinking-off:$effort" --log-dir "$root/$dir" \
          || echo "FAILED: $model $dir"
      done ;;
    *) echo "unknown stage $stage" >&2; exit 2 ;;
  esac
done
echo "E80 done for $name: $*"
