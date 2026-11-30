#!/usr/bin/env bash
# E111 runs, on one server. Run it as the COMMAND of cluster/submit.sh.
# Arguments: the reasoning effort of the "on" setting and of the "off" setting (none, or low for gpt-oss).
# src/calsb/e111.py@ranking_rule per setting, benchmark and arm; logs in $INSPECT_LOG_DIR/{on,off}/{gpqa,mmlu};
# caps $ON_TOKENS (on) and $OFF_TOKENS (off).
set -uo pipefail

# Everything runs inside main() and the file ends on the line that calls it (see cluster/reference.sh).
main() {
  status=0
  for setting in ${SETTINGS:-off on}; do
    effort="$1"; tag="thinking-${MODE_TAG:-on:$1}"; cap="${ON_TOKENS:-8192}"
    if [[ "$setting" == off ]]; then effort="$2"; tag="thinking-${OFF_TAG:-off}"; cap="${OFF_TOKENS:-1024}"; fi
    for bench in ${BENCHES:-gpqa mmlu}; do
      for arm in rank2 rank2_placebo student student_placebo; do
        echo "[$(date +%T)] $INSPECT_EVAL_MODEL, e111 $setting $bench $arm, effort $effort"
        inspect eval src/calsb/e111.py@ranking_rule -T bench="$bench" -T arm="$arm" --reasoning-effort "$effort" \
          --max-tokens "$cap" --max-connections "${MAX_CONNECTIONS:-128}" --timeout 3600 -M client_timeout=3600 \
          --retry-on-error 2 --fail-on-error 0.02 --log-buffer 200 --display log --log-dir "$INSPECT_LOG_DIR/$setting/$bench" \
          --tags "e111,cond-e111-$setting-$bench-$arm,$tag" ${LIMIT:+--limit "$LIMIT"} || status=1
      done
    done
  done
  return "$status"
}

main "$@"; exit "$?"
