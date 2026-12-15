#!/usr/bin/env bash
# Second queue reader for a model server that job3.sh already runs (written 2026-12-08). It runs as an extra step inside the same
# allocation (srun --overlap --jobid JOB), finds the vLLM server's port and API key from the running process, and works through
# control/queue-QUEUE exactly as job3.sh does. With two readers the server always has work: one queue's slow last replies no longer
# leave the GPUs idle. The two queues must never name the same stage (both would write the same .tmp file).
# Usage: worker2.sh "PRESET|TAG|WHO|ON_EFFORT|QUEUE|unused|RUN_ARGS"
set -uo pipefail
W=/sc/scratch/tobias.hornbogen/calsb/assemble-2026-12-06
source "$W/cluster/env.sh"
source "$W/cluster/models.sh"
IFS='|' read -r preset tag who on queue _ rextra <<<"$1"
calsb_model_preset "$preset"
qfile="$W/control/queue-$queue"
pid="$(pgrep -u "$USER" -f 'vllm serve' | head -n 1)"
[[ -n "$pid" ]] || { echo "no vllm serve process on $(hostname)"; exit 1; }
port="$(tr '\0' '\n' <"/proc/$pid/cmdline" | grep -A1 -x -- '--port' | tail -n 1)"
VLLM_API_KEY="$(tr '\0' '\n' <"/proc/$pid/environ" | sed -n 's/^VLLM_API_KEY=//p')"
export VLLM_API_KEY PYTHONDONTWRITEBYTECODE=1
export VLLM_BASE_URL="http://127.0.0.1:$port/v1" INSPECT_EVAL_MODEL="vllm/$MODEL_REPO"
curl -sf "http://127.0.0.1:$port/health" >/dev/null || { echo "server on port $port not healthy"; exit 1; }
echo "[$(date +%T)] Second reader on $(hostname): server pid $pid, port $port, queue $qfile"
n=0
while :; do
  [[ -f "$W/control/stop" ]] && { echo "[$(date +%T)] control/stop found; leaving."; break; }
  curl -sf "http://127.0.0.1:$port/health" >/dev/null || { echo "[$(date +%T)] server gone; leaving."; break; }
  line="$(sed -n "$((n + 1))p" "$qfile" 2>/dev/null)"
  if [[ -z "$line" ]]; then sleep 15; continue; fi
  n=$((n + 1))
  [[ "$line" == END ]] && break
  read -r stage more <<<"$line"
  # shellcheck disable=SC2086
  "$CALSB_VLLM_ENV/bin/python" "$W/scripts/run3.py" --tag "$tag" --who "$who" --on "$on" --data "$W/data" --out "$W/out" \
    --stage "$stage" $rextra $more || echo "[$(date +%T)] stage $line failed"
done
echo "[$(date +%T)] Second reader $queue finished."
