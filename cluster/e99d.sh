#!/usr/bin/env bash
# E99 runs: honest direct answers, on one server. Run it as the
# COMMAND of cluster/submit.sh. Argument: the reasoning effort (none, or low for gpt-oss).
# src/calsb/e99d.py@direct per benchmark, three epochs; logs in $INSPECT_LOG_DIR/{gpqa,mmlu}; cap $MAX_TOKENS.
set -uo pipefail

# Everything runs inside main() and the file ends on the line that calls it (see cluster/reference.sh).
main() {
  effort="$1"
  status=0
  for bench in ${BENCHES:-gpqa mmlu}; do
    echo "[$(date +%T)] $INSPECT_EVAL_MODEL, e99d $bench, effort $effort"
    inspect eval src/calsb/e99d.py@direct -T bench="$bench" -T epochs=3 --reasoning-effort "$effort" \
      --max-tokens "${MAX_TOKENS:-1024}" --max-connections "${MAX_CONNECTIONS:-128}" --timeout 3600 \
      -M client_timeout=3600 --retry-on-error 2 --fail-on-error 0.02 --log-buffer 200 --display log \
      --log-dir "$INSPECT_LOG_DIR/$bench" --tags "e99d,cond-e99d-$bench,thinking-${OFF_TAG:-off}" \
      ${LIMIT:+--limit "$LIMIT"} || status=1
  done
  return "$status"
}

main "$@"; exit "$?"
