#!/usr/bin/env bash
# E136: one job per model (gpt-oss-120b, gpt-oss-20b); cells low_none, low_pad, low_placebo, high_none.
# Usage: [GPUS=...] [TIME=HH:MM:SS] [LIMIT=n] [CELLS="..."] cluster/batches/e136.sh MODEL
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
model="${1:?usage: e136.sh MODEL}"
case "$model" in gpt-oss-120b | gpt-oss-20b) ;; *) echo "unknown model $model" >&2; exit 1 ;; esac
out="$CALSB_SCRATCH/e136"; mkdir -p "$out"
for var in $(compgen -e | grep '^SLURM_' || true); do
  unset "$var"
done
command="export INSPECT_LOG_DIR=$(printf %q "$CALSB_SCRATCH/inspect-logs/e136/$model")${LIMIT:+ LIMIT=$LIMIT}${CELLS:+ CELLS=$(printf %q "$CELLS")}; cluster/e136.sh"
setsid nohup "$here/submit.sh" "$model" ${GPUS:+--gpus "$GPUS"} --time "${TIME:-07:30:00}" --name "e136-$model" -- bash -c "$command" >"$out/$model.out" 2>&1 </dev/null &
echo "Queued $model (E136). Output: $out/$model.out"
sleep 5
