#!/usr/bin/env bash
# E26 meta-discussion judge: Llama-3.3-70B-Instruct (four A40s) reads the compliant replies of the given models' E26 logs
# (src/calsb/e26/cotcontrol.py@cotcontrol_meta, the suite's judge prompt) and marks whether the reasoning mentions the
# constraint. JUDGE=cotcontrol_fixed SUFFIX=fixed runs the second judge pass. Usage: [TIME=HH:MM:SS] [GPUS=a40:4|rtx_pro_6000:2] cluster/batches/e26-meta.sh MODEL [MODEL ...]  Logs: inspect-logs/${LOGROOT:-e26}-meta/MODEL.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
[ "$#" -gt 0 ] || { echo "usage: e26-meta.sh MODEL [MODEL ...]" >&2; exit 1; }
for var in $(compgen -e | grep '^SLURM_' || true); do
  unset "$var"
done
command="status=0;"
for model in "$@"; do
  command+=" inspect eval src/calsb/e26/cotcontrol.py@${JUDGE:-cotcontrol_meta} -T log_dirs=$(printf %q "$CALSB_SCRATCH/inspect-logs/${LOGROOT:-e26}/$model")"
  command+=" --max-connections 128 --timeout 1800 -M client_timeout=1800 --retry-on-error 2 --fail-on-error 0.02 --display log"
  command+=" --log-dir $(printf %q "$CALSB_SCRATCH/inspect-logs/${LOGROOT:-e26}-${SUFFIX:-meta}/$model") || status=1;"
done
command+=" exit \$status"
mkdir -p "$CALSB_SCRATCH/e26"
CALSB_VLLM_EXTRA_ARGS="--max-model-len 32768" setsid nohup "$here/submit.sh" llama3.3-70b --gpus "${GPUS:-a40:4}" \
  --time "${TIME:-04:00:00}" --name e26-meta -- bash -c "$command" >"$CALSB_SCRATCH/e26/meta.out" 2>&1 </dev/null &
echo "Queued the E26 judge. Output: $CALSB_SCRATCH/e26/meta.out"
sleep 5
