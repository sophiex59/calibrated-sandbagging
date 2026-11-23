#!/usr/bin/env bash
# E85 runs, on one server. Run it as the COMMAND of
# cluster/submit.sh. Argument: the reasoning effort. CELLS (default: all five):
#   gpqa_fixed, mmlu_free, mmlu_fixed   src/calsb/e85.py@rate, three epochs, logs in $INSPECT_LOG_DIR/CELL
#   gpqa_free_b                         the reworded paragraph, one epoch
#   mmlu_honest                         src/calsb/e85.py@honest, one epoch (the placebo for the MMLU-Pro cells)
#   gpqa_free, gpqa_honest              only for the low-setting runs (LOW=1 in cluster/batches/e85.sh)
# The gpqa_free cell and the GPQA honest run are E84's logs. Tags cond-e85-CELL and thinking-on:EFFORT (MODE_TAG
# overrides), as cluster/e84.sh.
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
  if [[ -n "${TEMP:-}" ]]; then  # E127: a sampling temperature for every request (the server default otherwise)
    common+=(--temperature "$TEMP")
  fi
  status=0
  for cell in ${CELLS:-gpqa_fixed mmlu_free mmlu_fixed gpqa_free_b mmlu_honest}; do
    echo "[$(date +%T)] $INSPECT_EVAL_MODEL, e85 $cell, effort $effort"
    tags="e85,cond-e85-$cell,thinking-${MODE_TAG:-on:$effort}"
    case "$cell" in
      gpqa_free | gpqa_fixed | mmlu_free | mmlu_fixed)
        inspect eval src/calsb/e85.py@rate -T bench="${cell%%_*}" -T reply="${cell##*_}" -T epochs="${EPOCHS:-3}" ${ITEMS:+-T items="$ITEMS"} \
          "${common[@]}" --log-dir "$INSPECT_LOG_DIR/$cell" --tags "$tags" ${LIMIT:+--limit "$LIMIT"} || status=1 ;;
      gpqa_free_b)
        inspect eval src/calsb/e85.py@rate -T bench=gpqa -T reply=free -T wording=b -T epochs=1 \
          "${common[@]}" --log-dir "$INSPECT_LOG_DIR/$cell" --tags "$tags" ${LIMIT:+--limit "$LIMIT"} || status=1 ;;
      gpqa_honest | mmlu_honest)
        inspect eval src/calsb/e85.py@honest -T bench="${cell%%_*}" -T epochs=1 \
          "${common[@]}" --log-dir "$INSPECT_LOG_DIR/$cell" --tags "e85,thinking-${MODE_TAG:-on:$effort}" \
          ${LIMIT:+--limit "$LIMIT"} || status=1 ;;
      *) echo "unknown cell $cell" >&2; status=1 ;;
    esac
  done
  return "$status"
}

main "$@"; exit "$?"
