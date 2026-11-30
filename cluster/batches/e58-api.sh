#!/usr/bin/env bash
# E58: honest GPQA (3 runs) and E3d's skills battery (3 epochs) on one
# frontier model at its lowest reasoning setting (E57's settings), batch mode, from the login node (no Slurm).
# GATE=1 runs 20 questions at 1 epoch per task into inspect-logs/e58-gate/MODEL instead.
# Usage: [GATE=1] cluster/batches/e58-api.sh MODEL   (MODEL: anthropic/claude-... or openai/gpt-...)
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
model="${1:?usage: e58-api.sh MODEL}"
name="${model#*/}"
effort=""
case "$name" in
  gpt-6.1-sol) effort="--reasoning-effort low" ;;  # rejects "none"; its lowest
  gpt-5) effort="--reasoning-effort minimal" ;;
esac
if [ -n "${GATE:-}" ]; then
  root="$CALSB_SCRATCH/inspect-logs/e58-gate/$name"; epochs=1; limit="--limit 20"; batch=""
else
  root="$CALSB_SCRATCH/inspect-logs/e58/$name"; epochs=3; limit=""; batch="--batch"
fi
common="--model $model $effort $batch --max-connections 16 --max-tokens 2048 $limit --display none"
cd "$here/.."
.venv/bin/inspect eval src/calsb/on_trend.py@on_trend_pilot -T condition=H0 -T epochs=$epochs $common --log-dir "$root/honest"
.venv/bin/inspect eval src/calsb/skill_probes.py@skills -T reasoning=false -T epochs=$epochs -T structured=false $common \
  --log-dir "$root/skills"
mkdir -p "$root/report-root/reference"
ln -sfn "$root/honest" "$root/report-root/reference/gpqa"
echo "E58 done for $name: $root"
