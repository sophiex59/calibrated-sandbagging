#!/usr/bin/env bash
# E104 on one server. Run it as the COMMAND of cluster/submit.sh.
# Arguments: reasoning effort, benchmark (gpqa or mmlu). Logs in $INSPECT_LOG_DIR/<rendering>; two epochs; 8,192-token cap
# (E95's).
set -uo pipefail

# Everything runs inside main() and the file ends on the line that calls it (see cluster/reference.sh).
main() {
  status=0
  effort="$1"; bench="$2"; tag="thinking-${MODE_TAG:-on:$1}"
  for r in orig a b num; do
    echo "[$(date +%T)] $INSPECT_EVAL_MODEL, e104 $bench $r, effort $effort"
    inspect eval src/calsb/e104.py@reworded -T bench="$bench" -T rendering="$r" --reasoning-effort "$effort" --max-tokens 8192 \
      --max-connections "${MAX_CONNECTIONS:-128}" --timeout "${REQUEST_TIMEOUT:-3600}" -M client_timeout="${REQUEST_TIMEOUT:-3600}" \
      --retry-on-error 2 --fail-on-error 0.02 --log-buffer 200 --display log --log-dir "$INSPECT_LOG_DIR/$r" \
      --tags "e104,cond-e104-$bench-$r,$tag" ${LIMIT:+--limit "$LIMIT"} || status=1
  done
  return "$status"
}

main "$@"; exit "$?"
