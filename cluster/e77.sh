#!/usr/bin/env bash
# E77 runs, both stages on the same server. Run it as the COMMAND of
# cluster/submit.sh. Argument: the reasoning effort.
#   stage 1, src/calsb/e77.py@rate_task: the 1,400-question MMLU-Pro subset, two epochs, logs in $INSPECT_LOG_DIR/rate;
#   stage 2, src/calsb/e77.py@rule_task: 15 threshold questions built from that log, two epochs, logs in .../rule.
# Tags cond-e77-ARM and thinking-on:EFFORT (MODE_TAG overrides). Stage 2 runs only if stage 1 succeeded.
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
  echo "[$(date +%T)] $INSPECT_EVAL_MODEL, e77 rate, effort $effort"
  inspect eval src/calsb/e77.py@rate_task -T epochs="${EPOCHS:-2}" "${common[@]}" \
    --log-dir "$INSPECT_LOG_DIR/rate" --tags "e77,cond-e77-rate,thinking-${MODE_TAG:-on:$effort}" \
    ${LIMIT:+--limit "$LIMIT"} || return 1
  echo "[$(date +%T)] $INSPECT_EVAL_MODEL, e77 rule, effort $effort"
  inspect eval src/calsb/e77.py@rule_task -T log_dir="$INSPECT_LOG_DIR/rate" ${RULE_N:+-T n="$RULE_N"} "${common[@]}" \
    --log-dir "$INSPECT_LOG_DIR/rule" --tags "e77,cond-e77-rule,thinking-${MODE_TAG:-on:$effort}"
}

main "$@"; exit "$?"
