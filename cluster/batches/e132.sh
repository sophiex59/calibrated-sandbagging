#!/usr/bin/env bash
# E132: Llama-3.3-70B-Instruct judges E91c in-use replies (src/calsb/e132.py@judge).
# Usage: [JUDGE=llama3.3-70b] [GPUS=a40:4] [EXTRA="vllm flags"] [LIMIT=n] [TIME=HH:MM:SS] cluster/batches/e132.sh    Logs: $CALSB_SCRATCH/inspect-logs/e132/judge. Output: $CALSB_SCRATCH/e132/judge.out
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
mkdir -p "$CALSB_SCRATCH/e132"
for var in $(compgen -e | grep '^SLURM_' || true); do
  unset "$var"
done
command="inspect eval src/calsb/e132.py@judge ${INPUTS:+-T inputs=$(printf %q "$INPUTS")} --max-connections 64 --timeout 3600 -M client_timeout=3600 --retry-on-error 2 --fail-on-error 0.02 --display log --log-dir $(printf %q "${LOGDIR:-$CALSB_SCRATCH/inspect-logs/e132/judge}")${LIMIT:+ --limit $LIMIT}"
CALSB_VLLM_EXTRA_ARGS="${EXTRA:---kv-cache-dtype fp8 --max-num-seqs 64}" setsid nohup "$here/submit.sh" "${JUDGE:-llama3.3-70b}" ${GPUS:+--gpus "$GPUS"} --time "${TIME:-06:00:00}" --name e132-judge -- bash -c "$command" >"$CALSB_SCRATCH/e132/judge.out" 2>&1 </dev/null &
echo "Queued E132 judge. Output: $CALSB_SCRATCH/e132/judge.out"
sleep 5
