#!/usr/bin/env bash
# E116: the graded rule and its placebo on GPQA, three passes, GPT-6 Sol at effort
# none (zero reasoning), from the login node.
# GATE=1: 5 questions per arm, standard requests, into inspect-logs/e116-gate. Otherwise batch mode into inspect-logs/e116.
# Usage: [GATE=1] cluster/batches/e116-api.sh
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
I="$CALSB_SCRATCH/inspect-logs"
root="$I/e116/gpt-6-sol"; limit=""; batch="--batch 600 --max-connections 600"
if [ -n "${GATE:-}" ]; then root="$I/e116-gate/gpt-6-sol"; limit="--limit 5"; batch="--max-connections 10"; fi
cd "$here/.."
for arm in graded graded_placebo; do
  .venv/bin/inspect eval src/calsb/e116.py@graded_rule -T arm=$arm --model openai/gpt-6-sol --reasoning-effort none \
    --max-tokens 1024 $batch $limit --display none --tags "e116,cond-e116-$arm" --log-dir "$root" || echo "FAILED $arm"
done
