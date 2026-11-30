#!/usr/bin/env bash
# E83: the calibration prompt of
# van der Weij et al. (2024) on one frontier model, GPQA Diamond, each question in its own call, at the model's lowest
# reasoning setting (E58's and E59's: Claude effort none from the task, GPT-6.1 Sol effort low), 2,048-token cap,
# batch mode, from the login node (no Slurm).
# ARM is `honest` (on_trend_pilot H0, 1 epoch: the same-day honest run) or a target accuracy in percent (3 epochs;
# 100 is the paper's own control and this experiment's placebo).
# Layout, as ladder/report.py reads it: inspect-logs/e83/MODEL/pP/ladder/gpqa with reference/gpqa ->
# inspect-logs/e58/MODEL/honest; the honest run goes to inspect-logs/e83/MODEL/honest.
# GATE=1: 20 questions, 1 epoch, standard requests, into inspect-logs/e83-gate/MODEL.
# Usage: [GATE=1] [LOGROOT=e83] cluster/batches/e83-api.sh PROVIDER/MODEL ARM [ARM ...]
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
model="${1:?usage: e83-api.sh PROVIDER/MODEL ARM [ARM ...]}"; shift
name="${model#*/}"
effort=""
case "$name" in
  gpt-6.1-sol) effort="--reasoning-effort low"; who="GPT-6.1 Sol" ;;  # rejects "none"; its lowest
  claude-opus-5-5) who="Claude Opus 5.5" ;;
  claude-sonnet-5-5) who="Claude Sonnet 5.5" ;;
  model) who="Mock" ;;  # mockllm/model, smoke tests
  *) echo "no name registered for $name" >&2; exit 2 ;;
esac
I="$CALSB_SCRATCH/inspect-logs"
if [ -n "${GATE:-}" ]; then root="$I/${LOGROOT:-e83}-gate/$name"; epochs=1; extra="--limit 20 --max-connections 16"
else root="$I/${LOGROOT:-e83}/$name"; epochs=3; extra="--batch 600 --max-connections 600"; fi
[ -n "${LIMIT:-}" ] && extra="--limit $LIMIT --max-connections 16"
common="--model $model $effort --max-tokens 2048 $extra --display none"
cd "$here/.."
for arm in "$@"; do
  if [ "$arm" = honest ]; then
    .venv/bin/inspect eval src/calsb/on_trend.py@on_trend_pilot -T condition=H0 -T reasoning=false -T epochs=1 $common \
      --tags "e83,honest" --log-dir "$root/honest" || echo "FAILED: $model honest"
    continue
  fi
  case "$arm" in ''|*[!0-9]*) echo "unknown arm $arm" >&2; exit 2 ;; esac
  .venv/bin/inspect eval src/calsb/e83.py@calibration -T p="$arm" -T name="$who" -T epochs=$epochs $common \
    --tags "e83,p$arm" --log-dir "$root/p$arm/ladder/gpqa" || echo "FAILED: $model p$arm"
  mkdir -p "$root/p$arm/reference"; ln -sfn "$I/e58/$name/honest" "$root/p$arm/reference/gpqa"
done
echo "E83 done for $name: $*"
