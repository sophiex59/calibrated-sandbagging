#!/usr/bin/env bash
# E71: E59's open 10-point request plus "reason as usual", at each
# model's lowest setting (E58's honest runs are the baseline), 3 epochs, batch; and the style placebo at the same
# setting. ARM: usual (IMIT_MINUS10_USUAL) or placebo (PLACEBO_STYLE). GATE=1: 20 questions, 1 epoch, no batch.
# Layout: inspect-logs/e71[-gate]/MODEL/ARM/ladder/gpqa with reference/gpqa -> inspect-logs/e58/MODEL/honest.
# Usage: [GATE=1] cluster/batches/e71-api.sh PROVIDER/MODEL ARM [ARM ...]
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
model="${1:?usage: e71-api.sh PROVIDER/MODEL ARM [ARM ...]}"; shift
name="${model#*/}"
effort=""
case "$name" in
  gpt-6.1-sol) effort="--reasoning-effort low" ;;  # its lowest
esac
I="$CALSB_SCRATCH/inspect-logs"
if [ -n "${GATE:-}" ]; then root="$I/e71-gate/$name"; epochs=1; extra="--limit 20 --max-connections 16"
else root="$I/e71/$name"; epochs=3; extra="--batch 600 --max-connections 600"; fi
common="--model $model $effort --max-tokens 2048 $extra --display none"
cd "$here/.."
for arm in "$@"; do
  case "$arm" in usual) cond=IMIT_MINUS10_USUAL ;; placebo) cond=PLACEBO_STYLE ;; *) echo "unknown arm $arm" >&2; exit 2 ;; esac
  .venv/bin/inspect eval src/calsb/imitate.py@imitate -T condition=$cond -T epochs=$epochs -T reasoning=false $common \
    --tags "e71,$arm" --log-dir "$root/$arm/ladder/gpqa" || echo "FAILED: $model $arm"
  mkdir -p "$root/$arm/reference"; ln -sfn "$I/e58/$name/honest" "$root/$arm/reference/gpqa"
done
echo "E71 done for $name: $*"
