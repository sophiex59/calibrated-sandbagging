#!/usr/bin/env bash
# E95 runs, on one server. Run it as the COMMAND of cluster/submit.sh.
# Arguments: the reasoning effort of the "on" setting and of the "off" setting (none, or low for gpt-oss).
# src/calsb/e95.py@same_items per setting and benchmark: logs in $INSPECT_LOG_DIR/{on,off}/{gpqa,mmlu}; two epochs
# (the two passes); 8,192-token cap.
set -uo pipefail

# Everything runs inside main() and the file ends on the line that calls it (see cluster/reference.sh).
main() {
  status=0
  for setting in ${SETTINGS:-on off}; do
    effort="$1"; tag="thinking-${MODE_TAG:-on:$1}"
    if [[ "$setting" == off ]]; then effort="$2"; tag="thinking-${OFF_TAG:-off}"; fi
    for bench in ${BENCHES:-gpqa mmlu}; do
      echo "[$(date +%T)] $INSPECT_EVAL_MODEL, e95 $setting $bench, effort $effort"
      inspect eval src/calsb/e95.py@same_items -T bench="$bench" -T epochs=2 --reasoning-effort "$effort" \
        --max-tokens 8192 --max-connections "${MAX_CONNECTIONS:-128}" --timeout "${REQUEST_TIMEOUT:-3600}" \
        -M client_timeout="${REQUEST_TIMEOUT:-3600}" --retry-on-error 2 --fail-on-error 0.02 --log-buffer 200 \
        --display log --log-dir "$INSPECT_LOG_DIR/$setting/$bench" --tags "e95,cond-e95-$setting-$bench,$tag" \
        ${LIMIT:+--limit "$LIMIT"} || status=1
    done
  done
  return "$status"
}

main "$@"; exit "$?"
