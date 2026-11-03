#!/usr/bin/env bash
# Honest reference runs: condition H0, answer-only output, EPOCHS repeats (default 3). Run it
# as the COMMAND of cluster/submit.sh, naming the benchmark and the thinking modes to run on
# the same server:
#
#   cluster/submit.sh qwen3-8b --time 08:00:00 -- cluster/reference.sh mmlu_pro off on
#
# Benchmarks: gpqa (GPQA Diamond, 198 questions), mmlu_pro (1,400-question MMLU-Pro subset).
# Modes:
#   off         thinking off (reasoning_effort "none")
#   on          thinking on (reasoning_effort "high")
#   on:EFFORT   thinking on with another effort, for example on:low or on:xhigh
#
# Logs go to $INSPECT_LOG_DIR/reference/BENCHMARK, tagged with the mode. MAX_CONNECTIONS (default
# 64) sets how many questions are in flight at once; raise it for servers with spare KV cache.
# MAX_TOKENS caps each answer, thinking included. Without a cap, a few runaway answers can hold
# every slot for hours (DeepSeek V4 Flash generated 236k tokens per answer on GPQA). Keep it
# below the preset's --max-model-len minus the prompt: otherwise vLLM rejects every request,
# and Inspect scores the rejection message as a wrong answer instead of failing.
# REQUEST_TIMEOUT (default 7200 seconds) is how long Inspect waits for one answer. Inspect's own
# default is 600 seconds; a longer answer is then abandoned and retried from scratch, so long
# thinking never finishes and the answers that do finish are biased towards short reasoning.
# --timeout alone doesn't reach the HTTP client; the vLLM provider's client_timeout does.
set -uo pipefail

# Everything runs inside main() and the file ends on the line that calls it, so bash has
# read the whole file before it starts. Editing or deleting this file then can't break a
# job that is running it (on the network filesystem, a deleted file goes stale).
main() {
  benchmark="$1"
  shift
  case "$benchmark" in
    gpqa) task=(src/calsb/on_trend.py@on_trend_pilot -T condition=H0) ;;
    mmlu_pro) task=(src/calsb/reference.py@mmlu_pro_reference) ;;
    *) echo "Unknown benchmark: $benchmark (use gpqa or mmlu_pro)" >&2; exit 2 ;;
  esac

  status=0
  for mode in "$@"; do
    case "$mode" in
      off) args=(-T reasoning=false) ;;
      on) args=(-T reasoning=true) ;;
      on:*) args=(-T reasoning=true --reasoning-effort "${mode#on:}") ;;
      *) echo "Unknown mode: $mode" >&2; exit 2 ;;
    esac
    echo "[$(date +%T)] $INSPECT_EVAL_MODEL, $benchmark, thinking $mode"
    # A few samples can fail on a long run (for example a dropped connection); retry them and
    # tolerate up to 2% failures rather than lose the whole run.
    if [[ -n "${MAX_TOKENS:-}" ]]; then
      args+=(--max-tokens "$MAX_TOKENS")
    fi
    inspect eval "${task[@]}" -T answer_only=true -T epochs="${EPOCHS:-3}" "${args[@]}" \
      --max-connections "${MAX_CONNECTIONS:-64}" --timeout "${REQUEST_TIMEOUT:-7200}" \
      -M client_timeout="${REQUEST_TIMEOUT:-7200}" \
      --retry-on-error 2 --fail-on-error 0.02 \
      --log-buffer 100 \
      --log-dir "$INSPECT_LOG_DIR/reference/$benchmark" --tags "reference,thinking-$mode" \
      --display log || status=1
  done
  return "$status"
}

main "$@"; exit "$?"
