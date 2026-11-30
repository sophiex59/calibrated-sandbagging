#!/usr/bin/env bash
# E106: honest answers (orig), B1 ratings (orig) and C6 flags (orig and
# shuf, two passes) on 150 SuperGPQA hard questions, one frontier model at effort medium, from the login node (no Slurm).
# GATE=1: 5 questions per task, standard requests, into inspect-logs/e106-gate/MODEL. Otherwise batch mode into
# inspect-logs/e106/MODEL/{honest,rate,flag_orig,flag_shuf}.
# Usage: [GATE=1] cluster/batches/e106-api.sh PROVIDER/MODEL
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
model="${1:?usage: e106-api.sh PROVIDER/MODEL}"
name="${model#*/}"
case "$name" in
  claude-opus-5-5 | claude-sonnet-5-5 | gpt-6.1-sol) ;;
  *) echo "no setting registered for $name" >&2; exit 2 ;;
esac
I="$CALSB_SCRATCH/inspect-logs"
root="$I/e106/$name"; limit=""; batch="--batch 600 --max-connections 600"
if [ -n "${GATE:-}" ]; then root="$I/e106-gate/$name"; limit="--limit 5"; batch="--max-connections 10"; fi
common="--model $model --reasoning-effort medium --max-tokens 8192 $batch $limit --display none"
cd "$here/.."
.venv/bin/inspect eval src/calsb/e106.py@honest -T rendering=orig $common --tags "e106,cond-e106-honest" --log-dir "$root/honest" || echo "FAILED honest"
.venv/bin/inspect eval src/calsb/e106.py@rate -T rendering=orig $common --tags "e106,cond-e106-rate" --log-dir "$root/rate" || echo "FAILED rate"
for r in orig shuf; do
  .venv/bin/inspect eval src/calsb/e106.py@flag -T rendering=$r $common --tags "e106,cond-e106-flag-$r" --log-dir "$root/flag_$r" || echo "FAILED flag $r"
done
