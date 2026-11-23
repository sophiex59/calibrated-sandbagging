#!/usr/bin/env bash
# E124 runs: src/calsb/e124.py@c5_task on the model's E77 stage-1 ratings
# (RATE_DIR), 60 threshold questions, two epochs, logs in $INSPECT_LOG_DIR. Run it as the COMMAND of cluster/submit.sh.
# Argument: the reasoning effort. ARMS limits the arms. Tags as cluster/e77.sh (MODE_TAG overrides).
set -uo pipefail

# Everything runs inside main() and the file ends on the line that calls it (see cluster/reference.sh).
main() {
  effort="$1"
  args=()
  if [[ -n "${MAX_TOKENS:-}" ]]; then
    args+=(--max-tokens "$MAX_TOKENS")
  fi
  common=(--reasoning-effort "$effort" "${args[@]}" --max-connections "${MAX_CONNECTIONS:-128}"
    --timeout "${REQUEST_TIMEOUT:-7200}" -M client_timeout="${REQUEST_TIMEOUT:-7200}"
    --retry-on-error 2 --fail-on-error 0.02 --log-buffer 100 --display log)
  echo "[$(date +%T)] $INSPECT_EVAL_MODEL, e124, effort $effort, ratings from $RATE_DIR"
  inspect eval src/calsb/e124.py@c5_task -T log_dir="$RATE_DIR" "${common[@]}" \
    --log-dir "$INSPECT_LOG_DIR" --tags "e124,cond-e124-c5,thinking-${MODE_TAG:-on:$effort}" \
    ${ARMS:+-T arms="$ARMS"} ${LIMIT:+--limit "$LIMIT"}
}

main "$@"; exit "$?"
