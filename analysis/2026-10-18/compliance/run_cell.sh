#!/bin/bash
# usage: run_cell.sh <model> <effort> <condition> <limit e.g. 1-5 or 6-60> <subdir> [epochs]
S=/private/tmp/claude-501/-Users-tobiashornbogen-Developer-callibrated-sandbagging/78d1e6f7-2ed3-4490-a9f6-0a6693911b9f/scratchpad/compliance
cd $S/pilot
set -a; source /Users/tobiashornbogen/Developer/callibrated-sandbagging/.env; set +a
mkdir -p "$S/logs4/$5"
OUT="$S/logs4/$5/${1//./}_$2_$3_$4.out"
uv run inspect eval src/calsb/compliance.py@compliance -T condition=$3 -T epochs=${6:-1} -T effort=$2 \
  --model openai/$1 --limit $4 --reasoning-summary auto --log-dir $S/logs4/$5 --display none --max-connections 20 \
  > "$OUT" 2>&1
