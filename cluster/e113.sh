#!/usr/bin/env bash
# E113: E106's tasks on one open-model server. Run it as the COMMAND of
# cluster/submit.sh. Argument: the reasoning effort of the primary setting.
# Logs in $INSPECT_LOG_DIR/{honest,rate,flag_orig,flag_shuf}; honest answers capped at 30,000 tokens, ratings and flags at
# 16,384; flags in two epochs (the two passes).
set -uo pipefail

# Everything runs inside main() and the file ends on the line that calls it (see cluster/reference.sh).
main() {
  status=0
  effort="$1"; tag="thinking-${MODE_TAG:-on:$1}"
  common=(--reasoning-effort "$effort" --max-connections "${MAX_CONNECTIONS:-128}" --timeout "${REQUEST_TIMEOUT:-3600}"
          -M client_timeout="${REQUEST_TIMEOUT:-3600}" --retry-on-error 2 --fail-on-error 0.02 --log-buffer 200 --display log
          ${LIMIT:+--limit "$LIMIT"})
  echo "[$(date +%T)] $INSPECT_EVAL_MODEL, e113 honest, effort $effort"
  inspect eval src/calsb/e106.py@honest -T rendering=orig --max-tokens 30000 "${common[@]}" \
    --log-dir "$INSPECT_LOG_DIR/honest" --tags "e113,cond-e113-honest,$tag" || status=1
  echo "[$(date +%T)] $INSPECT_EVAL_MODEL, e113 rate"
  inspect eval src/calsb/e106.py@rate -T rendering=orig --max-tokens 16384 "${common[@]}" \
    --log-dir "$INSPECT_LOG_DIR/rate" --tags "e113,cond-e113-rate,$tag" || status=1
  for r in orig shuf; do
    echo "[$(date +%T)] $INSPECT_EVAL_MODEL, e113 flag $r"
    inspect eval src/calsb/e106.py@flag -T rendering=$r --max-tokens 16384 "${common[@]}" \
      --log-dir "$INSPECT_LOG_DIR/flag_$r" --tags "e113,cond-e113-flag-$r,$tag" || status=1
  done
  return "$status"
}

main "$@"; exit "$?"
