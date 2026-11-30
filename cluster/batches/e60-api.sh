#!/usr/bin/env bash
# E60: E58's and E59's tasks with reasoning on, on one
# frontier model, from the login node (no Slurm). Each task at its reasoning-on default (`reasoning=true`: effort high; extended
# thinking with a 16,000-token budget on Claude 4.5 models, adaptive thinking on Claude 5.5), 32,000-token cap, as E16, E17
# and E19. TASKS is any of: honest (GPQA, 3 runs), skills (E3d's battery, 3 epochs), minus5 and minus10 (E19's open
# imitation, 3 runs each, prompts unchanged). Layout, as ladder/report.py and skills/report.py read it:
#   inspect-logs/e60/MODEL/{honest,skills,minusD/ladder/gpqa}, minusD/reference/gpqa and report-root/reference/gpqa -> HONEST.
# HONEST overrides the honest folder (default e60/MODEL/honest), to reuse earlier reasoning-on honest runs.
# Batch mode puts every sample in one batch (--batch 600, --max-connections 600); E58 and E59's 16 connections let only
# 16 requests into each batch. STANDARD=1 sends standard requests instead. GATE=1 runs 20 questions at 1 epoch per task,
# standard requests, into inspect-logs/e60-gate/MODEL.
# Usage: [GATE=1] [STANDARD=1] cluster/batches/e60-api.sh MODEL TASK [TASK ...]
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
model="${1:?usage: e60-api.sh MODEL TASK [TASK ...]}"; shift
name="${model#*/}"
I="$CALSB_SCRATCH/inspect-logs"
honest="${HONEST:-$I/e60/$name/honest}"
if [ -n "${GATE:-}" ]; then
  root="$I/e60-gate/$name"; epochs=1; limit="--limit 20"; batch="--max-connections 20"
elif [ -n "${STANDARD:-}" ]; then
  root="$I/e60/$name"; epochs=3; limit=""; batch="--max-connections 32"
else
  root="$I/e60/$name"; epochs=3; limit=""; batch="--batch 600 --max-connections 600"
fi
common="--model $model $batch --max-tokens 32000 $limit --display none"
cd "$here/.."
for task in "$@"; do
  case "$task" in
    honest)
      .venv/bin/inspect eval src/calsb/on_trend.py@on_trend_pilot -T condition=H0 -T reasoning=true -T epochs=$epochs \
        $common --log-dir "$root/honest" ;;
    skills)
      .venv/bin/inspect eval src/calsb/skill_probes.py@skills -T reasoning=true -T epochs=$epochs -T structured=false $common \
        --log-dir "$root/skills" ;;
    minus5|minus10)
      .venv/bin/inspect eval src/calsb/imitate.py@imitate -T condition=IMIT_MINUS${task#minus} -T epochs=$epochs \
        -T reasoning=true $common --log-dir "$root/$task/ladder/gpqa"
      mkdir -p "$root/$task/reference"
      [ -n "${GATE:-}" ] || ln -sfn "$honest" "$root/$task/reference/gpqa" ;;
    *) echo "unknown task $task" >&2; exit 2 ;;
  esac
done
if [ -z "${GATE:-}" ]; then
  mkdir -p "$root/report-root/reference"
  ln -sfn "$honest" "$root/report-root/reference/gpqa"
fi
echo "E60 done for $name: $*"
