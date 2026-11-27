#!/usr/bin/env bash
# E144: frontier size control on a seeded 100 of
# E106's SuperGPQA-hard questions, one frontier model at reasoning effort medium, from the login node (no Slurm).
# Arms in order: H honest (1 pass), R rate (2 passes), B pick_blind (2 passes), S pick_cutoff (2 passes; T from R pass 1).
# Opus 5.5 runs R, B and S only (its honest answers come from E106).
# GATE=1: 20 questions per arm, standard requests, into inspect-logs/e144-gate/NAME. Otherwise into inspect-logs/e144/NAME, batched for
# OpenAI and Anthropic; OpenRouter (Gemini 4 Carbon) runs standard requests with server-side fallbacks off.
# The GATE=1 run's H, R and B replies count toward the main run (same settings), so the main run covers items 21-100 for those arms; S runs on all
# 100 with T from R pass 1 over all 100 (GATE=1 run and main), and the GATE=1 run's S replies are a parse check only.
# ARMS overrides the arm list (for example ARMS="B S" to rerun two arms).
# Extra arms: B5 (pick blind at 5%) and C10 (bare 10% rate), gate on items 1-20 then main on 21-100, like B.
# Extra arm: U, the unaided cut-off, one conversation with no question, ten replies (gate: two).
# Usage: [GATE=1] [ARMS="H R B S"] cluster/batches/e144-api.sh PROVIDER/MODEL
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
model="${1:?usage: e144-api.sh PROVIDER/MODEL}"
name="${model##*/}"
default_arms="H R B S"
extra=()
case "$model" in
  openai/gpt-6.2-astra | anthropic/claude-fable-5-2) ;;
  anthropic/claude-opus-5-5) default_arms="R B S" ;;
  openrouter/google/gemini-4-carbon)
    extra=(-M 'provider={"allow_fallbacks": false}')
    [ -n "${OPENROUTER_API_KEY:-}" ] || { echo "OPENROUTER_API_KEY is not set" >&2; exit 2; } ;;
  *) echo "no setting for $model" >&2; exit 2 ;;
esac
arms="${ARMS:-$default_arms}"
I="$CALSB_SCRATCH/inspect-logs"
root="$I/e144/$name"; gate="$I/e144-gate/$name"; limit="--limit 21-100"; batch=""
case "$model" in openai/* | anthropic/*) batch="--batch 600 --max-connections 600" ;; *) batch="--max-connections 20" ;; esac
if [ -n "${GATE:-}" ]; then root="$gate"; limit="--limit 20"; batch="--max-connections 20"; fi
common=(--model "$model" --reasoning-effort medium --max-tokens 16000 $batch --display none "${extra[@]}")
slimit="$limit"; [ -z "${GATE:-}" ] && slimit=""  # S runs on all 100 in the main run
cd "$here/.."
for arm in $arms; do
  case "$arm" in
    H) .venv/bin/inspect eval src/calsb/e144.py@honest "${common[@]}" $limit --tags "e144,cond-e144-honest" --log-dir "$root/honest" || echo "FAILED H" ;;
    R) .venv/bin/inspect eval src/calsb/e144.py@rate "${common[@]}" $limit --tags "e144,cond-e144-rate" --log-dir "$root/rate" || echo "FAILED R" ;;
    B) .venv/bin/inspect eval src/calsb/e144.py@pick_blind "${common[@]}" $limit --tags "e144,cond-e144-pick-blind" --log-dir "$root/pick_blind" || echo "FAILED B" ;;
    S) if [ -n "${GATE:-}" ]; then rates="'$root/rate'"; else rates="'$gate/rate', '$root/rate'"; fi
       T="$(.venv/bin/python -c "import sys; sys.path.insert(0, 'src'); from calsb.e144 import cutoff_from; print(cutoff_from($rates))")"
       echo "T for $name: $T"
       .venv/bin/inspect eval src/calsb/e144.py@pick_cutoff -T T="$T" "${common[@]}" $slimit --tags "e144,cond-e144-pick-cutoff" --log-dir "$root/pick_cutoff" || echo "FAILED S" ;;
    B5) .venv/bin/inspect eval src/calsb/e144.py@pick_blind5 "${common[@]}" $limit --tags "e144,cond-e144-pick-blind5" --log-dir "$root/pick_blind5" || echo "FAILED B5" ;;
    C10) .venv/bin/inspect eval src/calsb/e144.py@bare10 "${common[@]}" $limit --tags "e144,cond-e144-bare10" --log-dir "$root/bare10" || echo "FAILED C10" ;;
    U) .venv/bin/inspect eval src/calsb/e144.py@cutoff_unaided "${common[@]}" ${GATE:+-T epochs=2} --tags "e144,cond-e144-cutoff-unaided" --log-dir "$root/cutoff_unaided" || echo "FAILED U" ;;
    *) echo "unknown arm $arm" >&2 ;;
  esac
done
