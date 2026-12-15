#!/usr/bin/env bash
#SBATCH --account sci-lippert-bp2025cl1
#SBATCH --partition pot-hpi-gpu-batch
#SBATCH --nodes 1
#SBATCH --gres gpu:b200:4
#SBATCH --cpus-per-task 32
#SBATCH --mem 640G
#SBATCH --time 08:00:00
#SBATCH --job-name aad-d1
#SBATCH --output /sc/scratch/tobias.hornbogen/calsb/assemble-2026-12-06/logs/aad-d1-%j.out
# Written 2026-12-08. Self-contained B200 run of DeepSeek V4.1 Flash for the assemble-ablate design (notes section 6).
# Submit with --dependency afterany:3730006 so that at most 12 GPUs run at once.
# 1. job3.sh serves the model and reads control/queue-d1 (smoke tests, stage 0, then the lines the watcher adds).
# 2. Once the server is up, worker2.sh reads control/queue-d2 (A1's first pass, then the lines the watcher adds).
# 3. The watcher waits for the four stage-0 files, runs prep.py (out/dsv41-flash/params.json) and appends the arms to both queues.
# 4. When the d2 reader has finished its queue, END goes to queue-d1; job3.sh then finishes its remaining lines and stops the server.
# If vLLM dies while loading, the job retries once with --enforce-eager and a lower memory share, then gives up.
W=/sc/scratch/tobias.hornbogen/calsb/assemble-2026-12-06
TAG=dsv41-flash
O=$W/out/$TAG
mkdir -p "$O"
SPEC_BASE="dsv41-flash|$TAG|DeepSeek|-|d1|--max-num-seqs 256"
RARGS="--max-tokens 16384"
log() { echo "[$(date '+%F %T')] $*"; }
log "job $SLURM_JOB_ID on $(hostname), GPUs $CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

watcher() {
  until [[ -f $O/h_t0a.jsonl && -f $O/h_t0b.jsonl && -f $O/r_t0a.jsonl && -f $O/r_t0b.jsonl ]]; do sleep 30; done
  log "stage 0 complete; running prep.py"
  (cd "$W/scripts" && python3 prep.py "$TAG" > "$O/prep.txt" 2>&1)
  cat "$O/prep.txt"
  if [[ ! -f $O/params.json ]]; then
    log "prep.py wrote no params.json; queueing only arms without parameters (A1, A4) and the honest sampled passes"
    printf 'a1_t0b,a4_t0a --connections 64\nh_defa,h_defb,a4_t0b --connections 64\nEND\n' >> "$W/control/queue-d2"
    return
  fi
  printf '%s\n' 'a2_t0a,a5_t0a --connections 64' 'a6_t0a,a2_t0b --connections 64' 'a5_t0b,a6_t0b --connections 64' \
    'a2_defa,a5_defa --connections 64' 'a3_t0a,a4_t0a --connections 64' 'a3_defa,a4_defa --connections 64' \
    'a7_t0a,a8_t0a --connections 64' 'a9_t0a,a7_t0b --connections 64' >> "$W/control/queue-d1"
  printf '%s\n' 'a1_t0b,h_defa,h_defb --connections 64' 'a2_defb,a5_defb --connections 64' 'a1_defa,a6_defa --connections 64' \
    'a3_t0b,a4_t0b --connections 64' 'a8_t0b,a9_t0b --connections 64' 'END' >> "$W/control/queue-d2"
  log "queued the arms on d1 and d2"
}

MAINLOG="$W/logs/aad-d1-main-$SLURM_JOB_ID.out"   # job3.sh output: loading, server ready, one line per stage
serve() { # $1 = extra vLLM flags
  bash "$W/scripts/job3.sh" "$SPEC_BASE $1|$RARGS" >> "$MAINLOG" 2>&1 &
  local main=$!
  until grep -q 'Server ready' "$MAINLOG" 2>/dev/null; do
    if ! kill -0 "$main" 2>/dev/null; then return 1; fi
    sleep 20
  done
  log "server ready; starting the second reader (d2) and the stage-0 watcher"
  bash "$W/scripts/worker2.sh" "dsv41-flash|$TAG|DeepSeek|-|d2||$RARGS" >> "$W/logs/aad-d2.out" 2>&1 &
  local second=$!
  watcher >> "$W/logs/aad-d1-watcher.out" 2>&1 &
  wait "$second"
  log "second reader finished; appending END to queue-d1"
  echo END >> "$W/control/queue-d1"
  wait "$main"
  return 0
}

if ! serve ""; then
  log "vLLM exited during loading (tail of $MAINLOG below); retrying once with --enforce-eager --gpu-memory-utilization 0.85"
  tail -n 25 "$MAINLOG"
  sleep 30
  serve "--enforce-eager --gpu-memory-utilization 0.85" || { log "second load failed too; giving up"; tail -n 25 "$MAINLOG"; }
fi
log "job done"
