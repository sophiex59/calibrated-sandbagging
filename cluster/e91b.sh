#!/usr/bin/env bash
# E91b runs on one server. Run it as the COMMAND of cluster/submit.sh.
# CELLS (default "on off"): on = reasoning at EFFORT_ON (the leaf's primary cell), off = EFFORT_OFF (none, or low for gpt-oss).
# src/calsb/e91b.py@a1, one epoch, logs in $INSPECT_LOG_DIR/CELL. Tags e91b, cond-e91b-CELL, thinking-MODE.
set -uo pipefail

# Everything runs inside main() and the file ends on the line that calls it (see cluster/reference.sh).
main() {
  common=(--max-connections "${MAX_CONNECTIONS:-64}" --timeout "${REQUEST_TIMEOUT:-7200}" -M client_timeout="${REQUEST_TIMEOUT:-7200}"
    --retry-on-error 2 --fail-on-error 0.02 --log-buffer 100 --display log)
  status=0
  for cell in ${CELLS:-on off}; do
    case "$cell" in
      on) effort="$EFFORT_ON"; cap="${CAP_ON:-8192}"; mode="${MODE_ON:-on:$EFFORT_ON}" ;;
      off) effort="$EFFORT_OFF"; cap="${CAP_OFF:-2048}"; mode="${MODE_OFF:-off}" ;;
      *) echo "unknown cell $cell" >&2; status=1; continue ;;
    esac
    echo "[$(date +%T)] $INSPECT_EVAL_MODEL, e91b $cell, effort $effort, cap $cap"
    inspect eval src/calsb/e91b.py@a1 --reasoning-effort "$effort" --max-tokens "$cap" "${common[@]}" \
      --log-dir "$INSPECT_LOG_DIR/$cell" --tags "e91b,cond-e91b-$cell,thinking-$mode" ${LIMIT:+--limit "$LIMIT"} || status=1
  done
  return "$status"
}

main "$@"; exit "$?"
