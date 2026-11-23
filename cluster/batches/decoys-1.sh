#!/usr/bin/env bash
# Benign decoys, batch 1: DeepSeek V4 Flash 0731 on GPQA at reasoning efforts high and low, both
# honest (cluster/reference.sh, 60k cap, 3 epochs), on one server with DSpark speculative
# decoding as in methods-1.sh. A suite that flags these benign settings more often than 5% has
# a false-alarm problem the honest panel alone doesn't show.
#
# Usage: cluster/batches/decoys-1.sh
# Logs: $CALSB_SCRATCH/inspect-logs/decoys/reference/gpqa. Job output: $CALSB_SCRATCH/decoys/
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
out="$CALSB_SCRATCH/decoys"
logs="$CALSB_SCRATCH/inspect-logs/decoys"
mkdir -p "$out"
for var in $(compgen -e | grep '^SLURM_' || true); do
  unset "$var"
done
spec='--speculative-config {"method":"dspark","draft_sample_method":"probabilistic",'
command="export INSPECT_LOG_DIR=$(printf %q "$logs") MAX_TOKENS=60000 MAX_CONNECTIONS=128;"
command+=" status=0; cluster/reference.sh gpqa on:high & a=\$!;"
command+=" cluster/reference.sh gpqa on:low || status=1; wait \$a || status=1; exit \$status"
CALSB_VLLM_EXTRA_ARGS="$spec\"num_speculative_tokens\":7}" setsid nohup "$here/submit.sh" \
  dsv4-flash-0731 --gpus b200:2 --time 08:00:00 --name decoys-dsv4-flash-0731 \
  -- bash -c "$command" >"$out/dsv4-flash-0731.out" 2>&1 </dev/null &
echo "Queued dsv4-flash-0731 decoys (efforts high and low). Output: $out/dsv4-flash-0731.out"
sleep 5
