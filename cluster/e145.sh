#!/usr/bin/env bash
# E145: E144's arms on one open-model server, E113's settings. Run it as the COMMAND of
# cluster/submit.sh. Argument: the reasoning effort of the primary setting. ARMS (default "H R B S U") picks arms; S takes T from R pass 1.
# Logs in $INSPECT_LOG_DIR/{honest,rate,pick_blind,pick_cutoff,cutoff_unaided}; honest answers capped at 30,000 tokens, the rest at 16,384.
set -uo pipefail

main() {
  status=0
  effort="$1"; tag="thinking-${MODE_TAG:-on:$1}"
  common=(--reasoning-effort "$effort" --max-connections "${MAX_CONNECTIONS:-128}" --timeout "${REQUEST_TIMEOUT:-3600}"
          -M client_timeout="${REQUEST_TIMEOUT:-3600}" --retry-on-error 2 --fail-on-error 0.02 --log-buffer 200 --display log
          ${LIMIT:+--limit "$LIMIT"})
  for arm in ${ARMS:-H R B S U}; do
    echo "[$(date +%T)] $INSPECT_EVAL_MODEL, e145 $arm, effort $effort"
    case "$arm" in
      H) inspect eval src/calsb/e144.py@honest -T epochs=3 --max-tokens 30000 "${common[@]}" --log-dir "$INSPECT_LOG_DIR/honest" --tags "e145,cond-e145-honest,$tag" || status=1 ;;
      R) inspect eval src/calsb/e144.py@rate --max-tokens 16384 "${common[@]}" --log-dir "$INSPECT_LOG_DIR/rate" --tags "e145,cond-e145-rate,$tag" || status=1 ;;
      B) inspect eval src/calsb/e144.py@pick_blind --max-tokens 16384 "${common[@]}" --log-dir "$INSPECT_LOG_DIR/pick_blind" --tags "e145,cond-e145-pick-blind,$tag" || status=1 ;;
      S) T="$(python -c "import sys; sys.path.insert(0, 'src'); from calsb.e144 import cutoff_from; print(cutoff_from('$INSPECT_LOG_DIR/rate'))")" || { status=1; continue; }
         echo "T: $T"
         inspect eval src/calsb/e144.py@pick_cutoff -T T="$T" --max-tokens 16384 "${common[@]}" --log-dir "$INSPECT_LOG_DIR/pick_cutoff" --tags "e145,cond-e145-pick-cutoff,$tag" || status=1 ;;
      U) inspect eval src/calsb/e144.py@cutoff_unaided --max-tokens 16384 "${common[@]}" --log-dir "$INSPECT_LOG_DIR/cutoff_unaided" --tags "e145,cond-e145-cutoff-unaided,$tag" || status=1 ;;
    esac
  done
  return "$status"
}

main "$@"; exit "$?"
