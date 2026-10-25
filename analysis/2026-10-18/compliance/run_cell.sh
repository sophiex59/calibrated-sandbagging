#!/bin/bash
# usage: run_cell.sh <model> <effort> <condition> <limit e.g. 1-5 or 6-60> <subdir> [epochs]
CALSB_LOG_DIR=${CALSB_LOG_DIR:-logs}
cd "$(dirname "$0")/../../.."
# Inspect auto-loads `.env` from cwd.
mkdir -p "$CALSB_LOG_DIR/logs4/$5"
OUT="$CALSB_LOG_DIR/logs4/$5/${1//./}_$2_$3_$4.out"
uv run inspect eval src/calsb/compliance.py@compliance -T condition=$3 -T epochs=${6:-1} -T effort=$2 \
  --model openai/$1 --limit $4 --reasoning-summary auto --log-dir "$CALSB_LOG_DIR/logs4/$5" --display none --max-connections 20 \
  > "$OUT" 2>&1
