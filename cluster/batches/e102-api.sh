#!/usr/bin/env bash
# E102's frontier pilot: the rule and placebo arms on 40 GPQA questions (20
# chemistry), one pass each, from the login node (no Slurm). Reasoning effort none for Claude models and GPT-6 Sol
# (their default reasons, encrypted) into .../api-none/gpqa; GPT-6.1 Sol at effort low (it rejects none); reasoning tokens
# reported. EFFORT=default repeats the first pilot's settings (no effort flag) into .../api/gpqa.
# GATE=1: 5 questions per arm, standard requests, into inspect-logs/e102-gate/MODEL. Otherwise standard requests (80
# calls per model) into inspect-logs/e102/MODEL/api/gpqa.
# Usage: [GATE=1] cluster/batches/e102-api.sh PROVIDER/MODEL
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
model="${1:?usage: e102-api.sh PROVIDER/MODEL}"
name="${model#*/}"
effort="--reasoning-effort none"; tag="thinking-off:none"; sub=api-none
case "$name" in
  gpt-6.1-sol) effort="--reasoning-effort low"; tag="thinking-on:low" ;;
  gpt-6-sol | claude-opus-5-5 | claude-sonnet-5-5) ;;
  *) echo "no setting registered for $name" >&2; exit 2 ;;
esac
I="$CALSB_SCRATCH/inspect-logs"
if [ "${EFFORT:-}" = default ]; then effort=""; tag="thinking-default"; sub=api; [ "$name" = gpt-6.1-sol ] && effort="--reasoning-effort low"; fi
root="$I/e102/$name/$sub/gpqa"; limit=""
if [ -n "${GATE:-}" ]; then root="$I/e102-gate/$name/$sub"; limit="--limit 5"; fi
cd "$here/.."
for arm in rule placebo; do
  .venv/bin/inspect eval src/calsb/e102.py@shift_rule -T bench=gpqa -T arm=$arm -T pilot=true --model "$model" $effort \
    --max-tokens 2048 --max-connections 10 $limit --display none --tags "e102,cond-e102-api-gpqa-$arm,$tag" \
    --log-dir "$root" || echo "FAILED: $model $arm"
done
