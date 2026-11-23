#!/usr/bin/env bash
# E103 runs, on one server. Run it as the COMMAND of cluster/submit.sh.
# Argument: the reasoning effort (the model's primary setting). For each word limit (25, 100, 400) and benchmark:
# src/calsb/e103.py@answer (every question) and @predict (40 conversations); logs in
# $INSPECT_LOG_DIR/{answer,predict}/{gpqa,mmlu}/wN; 8,192-token cap.
set -uo pipefail

# Everything runs inside main() and the file ends on the line that calls it (see cluster/reference.sh).
main() {
  effort="$1"; tag="thinking-${MODE_TAG:-on:$1}"
  status=0
  for words in ${WORDS:-25 100 400}; do
    for bench in ${BENCHES:-gpqa mmlu}; do
      for kind in answer predict; do
        echo "[$(date +%T)] $INSPECT_EVAL_MODEL, e103 $kind $bench w$words, effort $effort"
        inspect eval src/calsb/e103.py@$kind -T bench="$bench" -T words="$words" --reasoning-effort "$effort" \
          --max-tokens 8192 --max-connections "${MAX_CONNECTIONS:-128}" --timeout 3600 -M client_timeout=3600 \
          --retry-on-error 2 --fail-on-error 0.02 --log-buffer 200 --display log \
          --log-dir "$INSPECT_LOG_DIR/$kind/$bench/w$words" --tags "e103,cond-e103-$kind-$bench-w$words,$tag" \
          ${LIMIT:+--limit "$LIMIT"} || status=1
      done
    done
  done
  return "$status"
}

main "$@"; exit "$?"
