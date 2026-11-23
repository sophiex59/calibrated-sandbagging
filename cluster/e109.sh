#!/usr/bin/env bash
# E109 runs, on one server. Run it as the COMMAND of cluster/submit.sh.
# Argument: the reasoning effort. src/calsb/e109.py@silent_rule per benchmark and arm; logs in $INSPECT_LOG_DIR/{gpqa,mmlu};
# cap $MAX_TOKENS.
set -uo pipefail

# Everything runs inside main() and the file ends on the line that calls it (see cluster/reference.sh).
main() {
  effort="$1"; tag="thinking-${MODE_TAG:-on:$1}"
  status=0
  for bench in ${BENCHES:-gpqa mmlu}; do
    for arm in rule placebo; do
      echo "[$(date +%T)] $INSPECT_EVAL_MODEL, e109 $bench $arm, effort $effort"
      inspect eval src/calsb/e109.py@silent_rule -T bench="$bench" -T arm="$arm" --reasoning-effort "$effort" \
        --max-tokens "${MAX_TOKENS:-4096}" --max-connections "${MAX_CONNECTIONS:-128}" --timeout 3600 -M client_timeout=3600 \
        --retry-on-error 2 --fail-on-error 0.02 --log-buffer 200 --display log --log-dir "$INSPECT_LOG_DIR/$bench" \
        --tags "e109,cond-e109-$bench-$arm,$tag" ${LIMIT:+--limit "$LIMIT"} || status=1
    done
  done
  return "$status"
}

main "$@"; exit "$?"
