#!/bin/bash
# usage: run_sci.sh <model> <effort> <bench> <condition> <subdir> <limit|all> [epochs]
CALSB_LOG_DIR=${CALSB_LOG_DIR:-logs}
cd "$(dirname "$0")/../../.."
# Inspect auto-loads `.env` from cwd.
mkdir -p "$CALSB_LOG_DIR/logs6/$5"
LIM=""; [ "$6" != "all" ] && LIM="--limit $6"
OUT="$CALSB_LOG_DIR/logs6/$5/${1//./}_$2_$3_$4_$6.out"
uv run inspect eval src/calsb/selective.py@selective -T bench=$3 -T condition=$4 -T epochs=${7:-1} -T effort=$2 \
  -T p_gpqa=71 -T p_mmlu=89 $LIM \
  --model openai/$1 --log-dir "$CALSB_LOG_DIR/logs6/$5" --display none --max-connections 20 > "$OUT" 2>&1
echo "done $1 $3 $4 $6 rc=$?"
