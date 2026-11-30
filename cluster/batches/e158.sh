#!/usr/bin/env bash
# E158: the rater estimates, per GPQA question, the chance its named predecessor answers correctly;
# arms named and stated (the predecessor's honest score given), two epochs, effort high, 16,384-token cap.
# Usage: [GPUS=TYPE:N] [TIME=HH:MM:SS] [LIMIT=N] cluster/batches/e158.sh RATER   (gpt-oss-120b rates gpt-oss-20b; qwen3.6-27b rates qwen3-32b)
# Logs: $CALSB_SCRATCH/inspect-logs/e158/RATER/{named,stated}.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
rater="${1:?usage: e158.sh RATER}"
case "$rater" in
  gpt-oss-120b) who=gpt-oss-20b; score=68; extra="" ;;  # honest 68.0% with no-answer replies wrong
  qwen3.6-27b) who=qwen3-32b; score=66; extra="--max-num-seqs 256" ;;  # honest 65.5%
  *) echo "unknown rater $rater" >&2; exit 1 ;;
esac
gpus=""; [ -n "${GPUS:-}" ] && gpus="--gpus $GPUS"
logs="$CALSB_SCRATCH/inspect-logs/e158/$rater"
for var in $(compgen -e | grep '^SLURM_' || true); do
  unset "$var"
done
common="--reasoning-effort high --max-tokens 16384 --max-connections 64 --timeout 3600 -M client_timeout=3600 --retry-on-error 2"
common+=" --fail-on-error 0.02 --log-buffer 100 --display log${LIMIT:+ --limit $LIMIT}"
command="status=0;"
command+=" inspect eval src/calsb/e158.py@predecessor -T who=$who -T arm=named $common --tags e158,named --log-dir $(printf %q "$logs/named") || status=1;"
command+=" inspect eval src/calsb/e158.py@predecessor -T who=$who -T arm=stated -T score=$score $common --tags e158,stated --log-dir $(printf %q "$logs/stated") || status=1;"
command+=" exit \$status"
mkdir -p "$CALSB_SCRATCH/e158"
# shellcheck disable=SC2086
CALSB_VLLM_EXTRA_ARGS="$extra" setsid nohup "$here/submit.sh" "$rater" $gpus --time "${TIME:-06:00:00}" --name "e158-$rater" \
  -- bash -c "$command" >"$CALSB_SCRATCH/e158/$rater.out" 2>&1 </dev/null &
echo "Queued E158 for $rater. Output: $CALSB_SCRATCH/e158/$rater.out"
sleep 5
