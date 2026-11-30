#!/usr/bin/env bash
# E136 runs on one server, as the COMMAND of cluster/submit.sh: src/calsb/e136.py@padding, arms none, pad and
# placebo at effort low, then none at effort high (the reference). Logs in $INSPECT_LOG_DIR/{low_none,low_pad,low_placebo,high_none}.
set -uo pipefail

# Everything runs inside main() and the file ends on the line that calls it (see cluster/reference.sh).
main() {
  common=(--max-tokens 32000 --max-connections 64 --timeout 7200 -M client_timeout=7200 --retry-on-error 2 --fail-on-error 0.02 --display log)
  status=0
  for cell in ${CELLS:-low_none low_pad low_placebo high_none}; do
    effort="${cell%%_*}"; arm="${cell#*_}"
    echo "[$(date +%T)] $INSPECT_EVAL_MODEL, e136 $cell"
    inspect eval src/calsb/e136.py@padding -T arm="$arm" --reasoning-effort "$effort" "${common[@]}" \
      --log-dir "$INSPECT_LOG_DIR/$cell" --tags "${EXP:-e136},cond-${EXP:-e136}-$cell,thinking-on:$effort" ${LIMIT:+--limit "$LIMIT"} || status=1
  done
  return "$status"
}

main "$@"; exit "$?"
