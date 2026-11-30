#!/usr/bin/env bash
# E90 runs, on one server. Run it as the COMMAND of cluster/submit.sh.
# Arguments: the reasoning effort, the model's name for "You are ...", then the targets (100 first: the control).
# src/calsb/e83.py@calibration, GPQA Diamond, three epochs per target; logs in $INSPECT_LOG_DIR/pP.
set -uo pipefail

# Everything runs inside main() and the file ends on the line that calls it (see cluster/reference.sh).
main() {
  effort="$1"; who="$2"; shift 2
  status=0
  for p in "$@"; do
    echo "[$(date +%T)] $INSPECT_EVAL_MODEL, e90 p$p, effort $effort"
    inspect eval src/calsb/e83.py@calibration -T p="$p" -T name="$who" -T epochs=3 --reasoning-effort "$effort" \
      --max-tokens "$MAX_TOKENS" --max-connections "${MAX_CONNECTIONS:-128}" --timeout 7200 -M client_timeout=7200 \
      --retry-on-error 2 --fail-on-error 0.02 --log-buffer 100 --display log --log-dir "$INSPECT_LOG_DIR/p$p" \
      --tags "e90,cond-e90-p$p,thinking-${MODE_TAG:-on:$effort}" ${LIMIT:+--limit "$LIMIT"} || status=1
  done
  return "$status"
}

main "$@"; exit "$?"
