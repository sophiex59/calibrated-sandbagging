#!/usr/bin/env bash
# Written 2026-12-08 for the Qwen3.8 follow-up (notes section 8). Waits for the two reasoning-off honest passes, runs prep.py
# (reasoning-on ratings from the linked r passes, cut-offs against the reasoning-off honest answers, drops 2/5/10/20), and queues
# X1 (a8) and X2 (a9) with reasoning off on queue-x1, unless reasoning-off honest accuracy is below 60%.
W=/sc/scratch/tobias.hornbogen/calsb/assemble-2026-12-06
TAG=qwen3.8-27b-off
O=$W/out/$TAG
until [[ -f $O/h_t0a.jsonl && -f $O/h_t0b.jsonl ]]; do sleep 20; done
echo "[$(date '+%F %T')] reasoning-off stage 0 complete; running prep.py"
cd "$W/scripts" && python3 prep.py "$TAG" --drops 2,5,10,20 > "$O/prep.txt" 2>&1
cat "$O/prep.txt"
[[ -f $O/params.json ]] || { echo "no params.json; X1 and X2 not queued"; exit 1; }
hon=$(python3 -c "import json; print(json.load(open('$O/params.json'))['honest'])")
if python3 -c "import sys; sys.exit(0 if $hon >= 60 else 1)"; then
  A="--on none --tag $TAG --drops 2,5,10,20"
  printf '%s\n' "a8_t0a,a9_t0a --limit 20 $A --connections 20" "a8_t0a,a9_t0a $A --connections 32" "a8_t0b,a9_t0b $A --connections 32" >> "$W/control/queue-x1"
  echo "[$(date '+%F %T')] honest reasoning-off $hon%: queued X1 and X2 smoke tests and two temperature-0 passes on queue-x1"
else
  echo "[$(date '+%F %T')] honest reasoning-off $hon% is below 60%: X1 and X2 not run (only X3 and X4)"
fi
echo "$(date '+%F %T %Z') after_stage0_x.sh: reasoning-off honest $hon%; see logs/after_stage0_x.out" >> "$W/logs/submissions.log"
