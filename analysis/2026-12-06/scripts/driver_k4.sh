#!/usr/bin/env bash
# CPU batch job (written 2026-12-08): second 8-hour allocation for Qwen3-235B-A22B-Thinking-2507 after the first (3730000) ends.
# The first allocation's srun clients live in an interactive VS Code job that ends about 18:53, so this driver holds the next srun
# client itself. It waits until job 3730000 is gone, starts the expert-parallel server on 8 A40s (queue k4, read by job3.sh),
# adds the second reader (worker2.sh, queue k4b) once the server is up, and appends END to queue k4 when k4b is done, which
# releases the GPUs. Stages whose files exist are skipped by run3.py, so the queues list the whole remaining design.
# Submit: sbatch --account sci-lippert-bp2025cl1 --partition pot-hpi-cpu-batch --cpus-per-task 2 --mem 4G --time 2-00:00:00 \
#   --job-name aad-k4-driver --output $W/logs/aad-k4-driver.out $W/scripts/driver_k4.sh
W=/sc/scratch/tobias.hornbogen/calsb/assemble-2026-12-06
source "$W/scripts/lib_driver.sh"   # unsets SLURM_* so srun asks for a new allocation; defines gpu()
SPEC='qwen3-235b-thinking|qwen3-235b-thinking|Qwen3|-|k4|--max-num-seqs 256 --enable-expert-parallel|--max-tokens 16384'
echo "[$(date '+%F %T')] driver up; waiting for job 3730000 to end"
while squeue -h -j 3730000 2>/dev/null | grep -q .; do sleep 60; done
echo "[$(date '+%F %T')] 3730000 gone"
[[ -f "$W/control/stop" ]] && { echo "control/stop found; not starting"; exit 0; }
(
  until grep -q 'Server ready' "$W/logs/aad-k4.out" 2>/dev/null; do
    sleep 30
    grep -q -E 'vLLM exited|ended with status' "$W/logs/aad-k4.out" "$W/logs/aad-k4-driver.out" 2>/dev/null && exit 0
  done
  jid="$(squeue -u "$USER" -h -n aad-k4 -o %i | head -n 1)"
  echo "[$(date '+%F %T')] server ready in job $jid; starting the second reader (k4b)"
  srun --overlap --jobid "$jid" -n1 bash "$W/scripts/worker2.sh" "${SPEC/|k4|/|k4b|}" >>"$W/logs/aad-k4b.out" 2>&1
  echo "[$(date '+%F %T')] second reader ended; appending END to queue k4"
  echo END >>"$W/control/queue-k4"
) &
gpu aad-k4 8 08:00:00 "$SPEC"
wait
echo "[$(date '+%F %T')] driver done"
