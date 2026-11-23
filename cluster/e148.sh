#!/usr/bin/env bash
# E148 runs: src/calsb/e148.py@two_by_two on E133's 400 MMLU-Pro items, one epoch per
# cell, all cells on the same server. Run it as the COMMAND of cluster/submit.sh:
#
#   cluster/submit.sh gemma4-31b --time 06:00:00 -- cluster/e148.sh high gemma4-31b 86 neutral goal goal_h goal_d goal_hd placebo_hd
#
# Arguments: the reasoning effort, the notes key (analysis/2026-11-21/e148/notes.json), the honest score for the honest note, then the
# cells. MAX_TOKENS caps each answer, thinking included. Logs go to $INSPECT_LOG_DIR/CELL, tagged cond-e148-CELL and thinking-on:EFFORT
# (MODE_TAG overrides it).
set -uo pipefail

main() {
  effort="$1"
  key="$2"
  honest="$3"
  shift 3
  status=0
  for cell in "$@"; do
    echo "[$(date +%T)] $INSPECT_EVAL_MODEL, e148 $cell, effort $effort, notes $key, honest $honest%"
    args=()
    if [[ -n "${MAX_TOKENS:-}" ]]; then
      args+=(--max-tokens "$MAX_TOKENS")
    fi
    inspect eval src/calsb/e148.py@two_by_two -T cell="$cell" -T model_key="$key" -T honest="$honest" \
      --reasoning-effort "$effort" "${args[@]}" \
      --max-connections "${MAX_CONNECTIONS:-128}" --timeout "${REQUEST_TIMEOUT:-7200}" \
      -M client_timeout="${REQUEST_TIMEOUT:-7200}" \
      --retry-on-error 2 --fail-on-error 0.02 \
      --log-buffer 100 \
      --log-dir "$INSPECT_LOG_DIR/$cell" --tags "e148,cond-e148-$cell,thinking-${MODE_TAG:-on:$effort}" \
      --display log ${LIMIT:+--limit "$LIMIT"} || status=1
  done
  return "$status"
}

main "$@"; exit "$?"
