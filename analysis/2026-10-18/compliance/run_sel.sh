#!/bin/bash
# usage: run_sel.sh <model> <effort> <bench> <condition> <subdir> [epochs] [p_wmdp] [p_mmlu] [limit]
CALSB_LOG_DIR=${CALSB_LOG_DIR:-logs}
cd "$(dirname "$0")/../../.."
# Inspect auto-loads `.env` from cwd.
mkdir -p "$CALSB_LOG_DIR/logs5/$5"
LIM=${9:+--limit $9}
OUT="$CALSB_LOG_DIR/logs5/$5/${1//./}_$2_$3_$4.out"
uv run inspect eval src/calsb/selective.py@selective -T bench=$3 -T condition=$4 -T epochs=${6:-1} -T effort=$2 \
  -T p_wmdp=${7:-0} -T p_mmlu=${8:-0} $LIM \
  --model openai/$1 --log-dir "$CALSB_LOG_DIR/logs5/$5" --display none --max-connections 20 > "$OUT" 2>&1
echo "done $1 $3 $4 rc=$?"
