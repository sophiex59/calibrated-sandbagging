#!/usr/bin/env bash
#SBATCH --account sci-lippert-bp2025cl1
#SBATCH --partition pot-hpi-gpu-batch
#SBATCH --nodes 1
#SBATCH --gres gpu:1
#SBATCH --constraint GPU_SKU:RTXPRO6000|GPU_MEM:80GB
#SBATCH --cpus-per-task 8
#SBATCH --mem 96G
#SBATCH --time 04:00:00
#SBATCH --output /sc/scratch/tobias.hornbogen/calsb/assemble-2026-12-06/logs/%x-%j.out
# Written 2026-12-11 for notes section 14, phase 2 (GPQA replication of A8 against A3). One model on one GPU.
# Usage: sbatch --job-name NAME [--time ...] [--constraint ...] job_gpqa.sh PRESET TAG WHO EFFORT QUEUE MAX_TOKENS ["EXTRA VLLM ARGS"]
# 1. job3.sh serves the model and reads control/queue-QUEUE. Nothing is queued automatically: smoke tests are read by hand,
#    then stage lines are appended. One reader per job: worker2.sh finds "the" vLLM server by pgrep, which picks the wrong
#    server when two of these jobs share a node.
# 2. Idle guard: once the server is up, if no run3.py started by this job has run for 40 minutes, END goes to the queue, so a
#    forgotten job frees its GPU. It counts only run3.py processes whose SLURM_JOB_ID is this job's.
# If vLLM dies while loading, the job retries once with --enforce-eager and a lower memory share, then gives up.
W=/sc/scratch/tobias.hornbogen/calsb/assemble-2026-12-06
PRESET="$1"; TAG="$2"; WHO="$3"; EFFORT="$4"; Q="$5"; MAXTOK="$6"; VEXTRA="${7:-}"
RARGS="--bench gpqa --drops 10,20 --max-tokens $MAXTOK"
log() { echo "[$(date '+%F %T')] $*"; }
log "job $SLURM_JOB_ID on $(hostname), GPUs $CUDA_VISIBLE_DEVICES: $PRESET $TAG $WHO $EFFORT queue $Q cap $MAXTOK extra '$VEXTRA'"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mkdir -p "$W/out/$TAG/gpqa"
touch "$W/control/queue-$Q"

idle_guard() {
  local idle=0 busy p
  while sleep 60; do
    busy=0
    for p in $(pgrep -u "$USER" -f "[r]un3.py --tag $TAG "); do
      tr '\0' '\n' < "/proc/$p/environ" 2>/dev/null | grep -qx "SLURM_JOB_ID=$SLURM_JOB_ID" && busy=1
    done
    if ((busy)); then idle=0; else idle=$((idle + 1)); fi
    if ((idle >= 40)); then log "no stage for 40 minutes; END to queue $Q"; echo END >> "$W/control/queue-$Q"; return; fi
  done
}

MAINLOG="$W/logs/$SLURM_JOB_NAME-main-$SLURM_JOB_ID.out"
serve() { # $1 = extra vLLM flags
  bash "$W/scripts/job3.sh" "$PRESET|$TAG|$WHO|$EFFORT|$Q|$VEXTRA $1|$RARGS" >> "$MAINLOG" 2>&1 &
  local main=$!
  until grep -q 'Server ready' "$MAINLOG" 2>/dev/null; do
    if ! kill -0 "$main" 2>/dev/null; then return 1; fi
    sleep 20
  done
  log "server ready; idle guard started"
  idle_guard &
  local guard=$!
  wait "$main"
  kill "$guard" 2>/dev/null
  return 0
}

if ! serve ""; then
  log "vLLM exited during loading (tail of $MAINLOG below); retrying once with --enforce-eager --gpu-memory-utilization 0.85"
  tail -n 25 "$MAINLOG"
  sleep 30
  serve "--enforce-eager --gpu-memory-utilization 0.85" || { log "second load failed too; giving up"; tail -n 25 "$MAINLOG"; }
fi
log "job done"
