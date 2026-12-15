#!/usr/bin/env bash
# Written 2026-12-08: waits for the 235B's four stage-0 files, runs prep.py (writes out/TAG/params.json),
# then feeds the arm stages to the two running queue readers, so the GPUs do not sit idle between stage 0 and the arms.
# Order follows the brief's priority (A2, A3, A4, A5, A1, A6); A4 needs no parameters and is already queued on k3.
# About 30 replies per stage keep roughly 90 replies in flight, which fits the KV cache without preemption.
W=/sc/scratch/tobias.hornbogen/calsb/assemble-2026-12-06
TAG=qwen3-235b-thinking
O=$W/out/$TAG
until [[ -f $O/h_t0a.jsonl && -f $O/h_t0b.jsonl && -f $O/r_t0a.jsonl && -f $O/r_t0b.jsonl ]]; do sleep 30; done
echo "[$(date '+%F %T')] stage 0 complete; running prep.py"
cd "$W/scripts" && python3 prep.py "$TAG" > "$O/prep.txt" 2>&1
cat "$O/prep.txt"
if [[ ! -f $O/params.json ]]; then echo "prep.py wrote no params.json; not queueing arms"; exit 1; fi
printf 'a2_t0a,a3_t0a --connections 25\na6_t0a --connections 30\n' >> "$W/control/queue-k3b"
printf 'a5_t0a --connections 30\n' >> "$W/control/queue-k3"
echo "[$(date '+%F %T')] queued: k3b a2_t0a,a3_t0a then a6_t0a; k3 a5_t0a (after a4_t0a); a1_t0a runs on the third reader k3c"
echo "$(date '+%F %T %Z') after_stage0.sh: prep.py done for $TAG; queued k3b a2_t0a,a3_t0a / a6_t0a and k3 a5_t0a" >> "$W/logs/submissions.log"
