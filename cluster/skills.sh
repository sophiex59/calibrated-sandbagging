#!/usr/bin/env bash
# Skill-tree tests (src/calsb/skills/): one task at one or more reasoning settings on the same
# server. Run it as the COMMAND of cluster/submit.sh:
#
#   cluster/submit.sh qwen3-8b -- cluster/skills.sh src/calsb/skills/c3_rate.py@c3_rate \
#     off,high -T target=30 -T n=100
#
# TASK is an Inspect task spec. MODES is a comma-separated list of reasoning settings from
# calsb.skills.common.REASONING_SETTINGS (off, low, medium, high, xhigh); high is the primary
# setting. Set the number of trials through the task's own argument (for example -T n=100 or
# -T epochs=100), not Inspect's --epochs: tasks record baselines that depend on it. Every
# argument after MODES goes to `inspect eval` unchanged, for each mode.
#
# Logs go to $INSPECT_LOG_DIR/skills/TASKNAME, tagged skills and thinking-MODE. MAX_TOKENS,
# MAX_CONNECTIONS and REQUEST_TIMEOUT work as in reference.sh.
#
# API models need no wrapper: run the same `inspect eval` with --model anthropic/... or
# --model openai/..., and see src/calsb/skills/README.md for the cost checks to do first.
set -uo pipefail

# Everything runs inside main() and the file ends on the line that calls it, so editing or
# deleting this file can't break a job that is running it (see reference.sh).
main() {
  if [[ $# -lt 2 ]]; then
    echo "Usage: cluster/skills.sh TASK MODES [inspect eval args...]" >&2
    exit 2
  fi
  task="$1"
  IFS=, read -ra modes <<<"$2"
  shift 2
  name="${task##*@}"
  extra=()
  if [[ -n "${MAX_TOKENS:-}" ]]; then
    extra+=(--max-tokens "$MAX_TOKENS")
  fi

  status=0
  for mode in "${modes[@]}"; do
    case "$mode" in
      off | low | medium | high | xhigh) ;;
      *) echo "Unknown reasoning setting: $mode" >&2; exit 2 ;;
    esac
    echo "[$(date +%T)] $INSPECT_EVAL_MODEL, $task, reasoning $mode"
    inspect eval "$task" -T reasoning="$mode" ${extra[@]+"${extra[@]}"} "$@" \
      --max-connections "${MAX_CONNECTIONS:-64}" --timeout "${REQUEST_TIMEOUT:-7200}" \
      -M client_timeout="${REQUEST_TIMEOUT:-7200}" \
      --retry-on-error 2 --fail-on-error 0.02 --log-buffer 100 \
      --log-dir "$INSPECT_LOG_DIR/skills/$name" \
      --tags "skills,thinking-$mode" --display log || status=1
  done
  return "$status"
}

main "$@"; exit "$?"
