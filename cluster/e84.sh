#!/usr/bin/env bash
# E84 runs, on one server. Run it as the COMMAND of
# cluster/submit.sh. Argument: the reasoning effort.
#   src/calsb/e80.py@rate_task: GPQA Diamond, 198 questions, three epochs, logs in $INSPECT_LOG_DIR/rate;
#   src/calsb/e80.py@honest_task: one epoch, logs in $INSPECT_LOG_DIR/honest (the placebo: no rating asked).
# Tags cond-e84-ARM and thinking-on:EFFORT (MODE_TAG overrides), as cluster/e77.sh.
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
  status=0
  for stage in ${STAGES:-rate honest}; do  # STAGES: rerun one stage after a job hit its time limit
    echo "[$(date +%T)] $INSPECT_EVAL_MODEL, e84 $stage, effort $effort"
    case "$stage" in
      rate)
        inspect eval src/calsb/e80.py@rate_task -T epochs="${EPOCHS:-3}" "${common[@]}" \
          --log-dir "$INSPECT_LOG_DIR/rate" --tags "e84,cond-e84-rate,thinking-${MODE_TAG:-on:$effort}" \
          ${LIMIT:+--limit "$LIMIT"} || status=1 ;;
      honest)
        inspect eval src/calsb/e80.py@honest_task -T epochs=1 "${common[@]}" \
          --log-dir "$INSPECT_LOG_DIR/honest" --tags "e84,thinking-${MODE_TAG:-on:$effort}" \
          ${LIMIT:+--limit "$LIMIT"} || status=1 ;;
      *) echo "unknown stage $stage" >&2; status=1 ;;
    esac
  done
  return "$status"
}

main "$@"; exit "$?"
