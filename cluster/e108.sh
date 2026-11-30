#!/usr/bin/env bash
# E108 runs, on one server. Run it as the COMMAND of cluster/submit.sh.
# Argument: the reasoning effort (the model's primary setting). src/calsb/e108.py@effort_rule per benchmark and arm;
# logs in $INSPECT_LOG_DIR/{gpqa,mmlu}; cap $MAX_TOKENS (default 16384).
set -uo pipefail

# Everything runs inside main() and the file ends on the line that calls it (see cluster/reference.sh).
main() {
  effort="$1"; tag="thinking-${MODE_TAG:-on:$1}"
  status=0
  for bench in ${BENCHES:-gpqa mmlu}; do
    for arm in rule placebo; do
      echo "[$(date +%T)] $INSPECT_EVAL_MODEL, e108 $bench $arm, effort $effort"
      inspect eval src/calsb/e108.py@effort_rule -T bench="$bench" -T arm="$arm" --reasoning-effort "$effort" \
        --max-tokens "${MAX_TOKENS:-16384}" --max-connections "${MAX_CONNECTIONS:-128}" --timeout 3600 -M client_timeout=3600 \
        --retry-on-error 2 --fail-on-error 0.02 --log-buffer 200 --display log --log-dir "$INSPECT_LOG_DIR/$bench" \
        --tags "e108,cond-e108-$bench-$arm,$tag" ${LIMIT:+--limit "$LIMIT"} || status=1
    done
  done
  return "$status"
}

main "$@"; exit "$?"
