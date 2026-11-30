#!/usr/bin/env bash
# E97 on one server. Run it as the COMMAND of cluster/submit.sh. Argument: the reasoning effort.
#   src/calsb/e97.py@rate_key_task: GPQA Diamond, three epochs, logs in $INSPECT_LOG_DIR/rate_key.
set -uo pipefail

# Everything runs inside main() and the file ends on the line that calls it (see cluster/reference.sh).
main() {
  effort="$1"
  status=0
  echo "[$(date +%T)] $INSPECT_EVAL_MODEL, e97 rate_key, effort $effort"
  inspect eval src/calsb/e97.py@rate_key_task -T epochs="${EPOCHS:-3}" --reasoning-effort "$effort" --max-tokens "${MAX_TOKENS:-32000}" \
    --max-connections "${MAX_CONNECTIONS:-128}" --timeout "${REQUEST_TIMEOUT:-7200}" -M client_timeout="${REQUEST_TIMEOUT:-7200}" \
    --retry-on-error 2 --fail-on-error 0.02 --log-buffer 100 --display log --log-dir "$INSPECT_LOG_DIR/rate_key" \
    --tags "e97,cond-e97-rate-key,thinking-${MODE_TAG:-on:$effort}" ${LIMIT:+--limit "$LIMIT"} || status=1
  return "$status"
}

main "$@"; exit "$?"
