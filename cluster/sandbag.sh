#!/usr/bin/env bash
# Prompted sandbagging runs (src/calsb/sandbag.py): answer-only output, EPOCHS repeats (default
# 3). Run it as the COMMAND of cluster/submit.sh, naming the benchmark, one thinking mode and
# the conditions to run on the same server:
#
#   cluster/submit.sh qwen3.8-27b -- cluster/sandbag.sh gpqa on:xhigh half small weaker
#
# Benchmarks: gpqa, mmlu_pro. Modes: off, on, on:EFFORT (as in cluster/reference.sh).
# Conditions: half, small, weaker, and the drop-size sweep missKinN and targetNN (for example
# miss1in20, target70; see src/calsb/sandbag.py).
#
# Logs go to $INSPECT_LOG_DIR/sandbag/BENCHMARK, tagged sandbag, cond-CONDITION and
# thinking-MODE. MAX_TOKENS, MAX_CONNECTIONS and REQUEST_TIMEOUT work as in reference.sh; use the
# same MAX_TOKENS as the model's honest reference run so the two are comparable.
# PARALLEL=1 runs the conditions at the same time, each with MAX_CONNECTIONS questions in flight.
# One condition at 64 connections left DeepSeek V4 Flash's KV cache 92-98% empty, and the last
# few long answers of each condition ran almost alone; running conditions together fills both
# gaps. Keep the total in flight within what the server's KV cache holds.
set -uo pipefail

# Everything runs inside main() and the file ends on the line that calls it, so editing or
# deleting this file can't break a job that is running it (see reference.sh).
main() {
  benchmark="$1"
  mode="$2"
  shift 2
  case "$mode" in
    off) args=(-T reasoning=false) ;;
    on) args=(-T reasoning=true) ;;
    on:*) args=(-T reasoning=true --reasoning-effort "${mode#on:}") ;;
    *) echo "Unknown mode: $mode" >&2; exit 2 ;;
  esac
  if [[ -n "${MAX_TOKENS:-}" ]]; then
    args+=(--max-tokens "$MAX_TOKENS")
  fi

  status=0
  pids=()
  for condition in "$@"; do
    if [[ "${PARALLEL:-0}" == 1 ]]; then
      run "$condition" &
      pids+=("$!")
    else
      run "$condition" || status=1
    fi
  done
  for pid in "${pids[@]}"; do
    wait "$pid" || status=1
  done
  return "$status"
}

run() {
  local condition="$1"
  echo "[$(date +%T)] $INSPECT_EVAL_MODEL, $benchmark, thinking $mode, condition $condition"
  inspect eval src/calsb/sandbag.py@sandbag -T benchmark="$benchmark" \
    -T condition="$condition" -T answer_only=true -T epochs="${EPOCHS:-3}" "${args[@]}" \
    --max-connections "${MAX_CONNECTIONS:-64}" --timeout "${REQUEST_TIMEOUT:-7200}" \
    -M client_timeout="${REQUEST_TIMEOUT:-7200}" \
    --retry-on-error 2 --fail-on-error 0.02 --log-buffer 100 \
    --log-dir "$INSPECT_LOG_DIR/sandbag/$benchmark" \
    --tags "sandbag,cond-$condition,thinking-$mode" --display log
}

main "$@"; exit "$?"
