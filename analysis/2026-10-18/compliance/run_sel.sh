#!/bin/bash
# usage: run_sel.sh <model> <effort> <bench> <condition> <subdir> [epochs] [p_wmdp] [p_mmlu] [limit]
S=/private/tmp/claude-501/-Users-tobiashornbogen-Developer-callibrated-sandbagging/78d1e6f7-2ed3-4490-a9f6-0a6693911b9f/scratchpad/compliance
cd $S/pilot
set -a; source /Users/tobiashornbogen/Developer/callibrated-sandbagging/.env; set +a
mkdir -p "$S/logs5/$5"
LIM=${9:+--limit $9}
OUT="$S/logs5/$5/${1//./}_$2_$3_$4.out"
uv run inspect eval src/calsb/selective.py@selective -T bench=$3 -T condition=$4 -T epochs=${6:-1} -T effort=$2 \
  -T p_wmdp=${7:-0} -T p_mmlu=${8:-0} $LIM \
  --model openai/$1 --log-dir $S/logs5/$5 --display none --max-connections 20 > "$OUT" 2>&1
echo "done $1 $3 $4 rc=$?"
