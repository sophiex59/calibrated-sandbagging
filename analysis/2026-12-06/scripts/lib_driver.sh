# Shared by the phase drivers. A driver is a CPU batch job that holds the srun clients for GPU allocations on the
# interactive partition (the A40 nodes reject sbatch). Chains and their GPU counts: S1 and S2 one A40 each, M two, L four
# (8 GPUs in total when all four chains run).
W=/sc/scratch/tobias.hornbogen/calsb/assemble-2026-12-06
for var in $(compgen -e | grep '^SLURM_' || true); do unset "$var"; done
gpu() { # name gpus time specs...
  local name="$1" n="$2" limit="$3"; shift 3
  if [[ -f "$W/control/stop" ]]; then echo "[$(date '+%F %T')] control/stop found; not starting $name"; return 0; fi
  echo "[$(date '+%F %T')] srun $name on $n A40(s), limit $limit"
  srun --account sci-lippert-bp2025cl1 --partition pot-hpi-gpu-interactive --nodes 1 --gres "gpu:a40:$n" \
    --cpus-per-task $((8 * n)) --mem "$((64 * n))G" --time "$limit" --job-name "$name" \
    bash "$W/scripts/job3.sh" "$@" >>"$W/logs/$name.out" 2>&1
  echo "[$(date '+%F %T')] $name ended with status $?"
}
# Wait until no job of mine whose name matches the pattern is queued or running (keeps a chain to one GPU job at a time).
wait_for() { while squeue -u "$USER" -h -o %j | grep -qE "$1"; do sleep 60; done; }
