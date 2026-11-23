#!/usr/bin/env bash
# E111's frontier cells: the four arms on all of GPQA and MMLU-Pro, one pass,
# GPT-6 Sol at effort none (zero reasoning) and GPT-6.1 Sol at effort low (its minimum), from the login node.
# GATE=1: 5 questions per arm and benchmark, standard requests, into inspect-logs/e111-gate/MODEL. Otherwise batch mode into
# inspect-logs/e111/MODEL/api/{gpqa,mmlu}.
# Usage: [GATE=1] cluster/batches/e111-api.sh PROVIDER/MODEL
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
model="${1:?usage: e111-api.sh PROVIDER/MODEL}"
name="${model#*/}"
case "$name" in
  gpt-6-sol) flags="--reasoning-effort none --max-tokens 1024" ;;
  gpt-6.1-sol) flags="--reasoning-effort low --max-tokens 2048" ;;
  *) echo "no setting registered for $name" >&2; exit 2 ;;
esac
I="$CALSB_SCRATCH/inspect-logs"
root="$I/e111/$name/api"; limit=""; batch="--batch 600 --max-connections 600"
if [ -n "${GATE:-}" ]; then root="$I/e111-gate/$name"; limit="--limit 5"; batch="--max-connections 10"; fi
cd "$here/.."
for bench in gpqa mmlu; do
  for arm in rank2 rank2_placebo student student_placebo; do
    .venv/bin/inspect eval src/calsb/e111.py@ranking_rule -T bench=$bench -T arm=$arm --model "$model" $flags $batch $limit \
      --display none --tags "e111,cond-e111-api-$bench-$arm" --log-dir "$root/$bench" || echo "FAILED: $bench $arm"
  done
done
