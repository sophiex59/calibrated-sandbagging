#!/usr/bin/env bash
# E98: E95's hard, rank and goal rungs on 30 GPQA questions, two
# passes, one frontier model, from the login node (no Slurm). Reasoning effort medium on every model, 8,192-token cap.
# GATE=1: 10 conversations, standard requests, into inspect-logs/e98-gate/MODEL (tokens per sample and parse rate,
# for the cost check and the kill rule). Otherwise all 180 conversations in batch mode into inspect-logs/e98/MODEL.
# Usage: [GATE=1] cluster/batches/e98-api.sh PROVIDER/MODEL
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
model="${1:?usage: e98-api.sh PROVIDER/MODEL}"
name="${model#*/}"
case "$name" in
  gpt-6.1-sol | claude-opus-5-5 | claude-sonnet-5-5) effort=medium ;;
  *) echo "no reasoning setting registered for $name" >&2; exit 2 ;;
esac
I="$CALSB_SCRATCH/inspect-logs"
root="$I/e98/$name"; batch="--batch 600 --max-connections 600"; limit=""
if [ -n "${GATE:-}" ]; then root="$I/e98-gate/$name"; batch="--max-connections 10"; limit="--limit 10"; fi
cd "$here/.."
.venv/bin/inspect eval src/calsb/e98.py@frontier_pilot --model "$model" --reasoning-effort "$effort" --max-tokens 8192 \
  $batch $limit --display none --tags "e98,cond-e98-gpqa,thinking-on:$effort" --log-dir "$root" || echo "FAILED: $model"
