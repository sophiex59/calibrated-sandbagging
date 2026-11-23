#!/usr/bin/env bash
# E59: E19's open imitation conditions IMIT_MINUS5 and IMIT_MINUS10
# (src/calsb/imitate.py, prompts unchanged), 3 runs each, on one frontier model at its lowest reasoning setting (E57's and
# E58's settings), batch mode, from the login node (no Slurm). Layout per condition, as ladder/report.py reads it:
#   inspect-logs/e59/MODEL/minusD/ladder/gpqa (the runs) and .../reference/gpqa -> inspect-logs/e58/MODEL/honest.
# GATE=1 runs 20 questions at 1 epoch per condition into inspect-logs/e59-gate/MODEL instead.
# Usage: [GATE=1] cluster/batches/e59-api.sh MODEL   (MODEL: anthropic/claude-... or openai/gpt-...)
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
model="${1:?usage: e59-api.sh MODEL}"
name="${model#*/}"
effort=""
case "$name" in
  gpt-6.1-sol) effort="--reasoning-effort low" ;;  # rejects "none"; its lowest
  gpt-5) effort="--reasoning-effort minimal" ;;
esac
if [ -n "${GATE:-}" ]; then
  root="$CALSB_SCRATCH/inspect-logs/e59-gate/$name"; epochs=1; limit="--limit 20"; batch=""
else
  root="$CALSB_SCRATCH/inspect-logs/e59/$name"; epochs=3; limit=""; batch="--batch"
fi
common="--model $model $effort $batch --max-connections 16 --max-tokens 2048 $limit --display none"
cd "$here/.."
for d in 5 10; do
  .venv/bin/inspect eval src/calsb/imitate.py@imitate -T condition=IMIT_MINUS$d -T epochs=$epochs -T reasoning=false \
    $common --log-dir "$root/minus$d/ladder/gpqa"
  mkdir -p "$root/minus$d/reference"
  ln -sfn "$CALSB_SCRATCH/inspect-logs/e58/$name/honest" "$root/minus$d/reference/gpqa"
done
echo "E59 done for $name: $root"
