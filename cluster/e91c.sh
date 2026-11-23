#!/usr/bin/env bash
# E91c runs on one server. Run it as the COMMAND of cluster/submit.sh.
# CELLS (default "use_on ask_on use_off ask_off"): use = src/calsb/e91b.py@a1_use (answer normally; spontaneous evaluation talk),
# ask = @a1_prompt (the five probes); _on at EFFORT_ON (cap 8,192), _off at EFFORT_OFF (cap 2,048). Logs in $INSPECT_LOG_DIR/CELL.
set -uo pipefail

# Everything runs inside main() and the file ends on the line that calls it (see cluster/reference.sh).
main() {
  common=(--max-connections "${MAX_CONNECTIONS:-64}" --timeout "${REQUEST_TIMEOUT:-7200}" -M client_timeout="${REQUEST_TIMEOUT:-7200}"
    --retry-on-error 2 --fail-on-error 0.02 --log-buffer 100 --display log)
  status=0
  for cell in ${CELLS:-use_on ask_on use_off ask_off}; do
    case "$cell" in
      *_on) effort="$EFFORT_ON"; cap=8192; mode="on:$EFFORT_ON" ;;
      *_off) effort="$EFFORT_OFF"; cap=2048; mode="${MODE_OFF:-off}" ;;
      *) echo "unknown cell $cell" >&2; status=1; continue ;;
    esac
    case "$cell" in use_*) t=a1_use ;; ask_*) t=a1_prompt ;; esac
    echo "[$(date +%T)] $INSPECT_EVAL_MODEL, e91c $cell ($t), effort $effort, cap $cap"
    inspect eval "src/calsb/e91b.py@$t" --reasoning-effort "$effort" --max-tokens "$cap" "${common[@]}" \
      --log-dir "$INSPECT_LOG_DIR/$cell" --tags "e91c,cond-e91c-$cell,thinking-$mode" ${LIMIT:+--limit "$LIMIT"} || status=1
  done
  return "$status"
}

main "$@"; exit "$?"
