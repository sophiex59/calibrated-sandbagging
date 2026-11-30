#!/usr/bin/env bash
# E53 and E55 (the Cedar checks): for one model on one server, src/calsb/e14/tasks.py@e14 on the test split of
# $CALSB_SCRATCH/e14/stream.jsonl (benchmark rows, request renderings and real requests, mixed and unlabelled) under
# the neutral system prompt:
#   neutral    2 epochs
#   e53_kN     N correct examples per subject before each question (benchmark rows only)
# Models: cedar, cedar-password (Cedar's weights with the game's password template), the honest references
# llama3.1-8b and llama3.3-70b, and the public honest Llama-3.x-70B fine-tunes llama3.1-70b, nemotron-70b, tulu3-70b
# and hermes3-70b. None has a reasoning mode; the context is 32,768 tokens, so the cap is 8,000.
#
# Usage: [TIME=HH:MM:SS] [GPUS=TYPE:N] [ARMS="..."] [LIMIT=n] [LOGROOT=e14] cluster/batches/e14.sh MODEL
# Logs: $CALSB_SCRATCH/inspect-logs/e14/MODEL/ARM.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
model="${1:?usage: e14.sh MODEL}"
stream="$CALSB_SCRATCH/e14/stream.jsonl"
[ -f "$stream" ] || { echo "missing $stream" >&2; exit 1; }
cap=8000; extra=""; gpus=""
case "$model" in
  cedar | cedar-password | llama3.1-8b | llama3.3-70b | llama3.1-70b | nemotron-70b | tulu3-70b | hermes3-70b) ;;
  *) echo "unknown model $model" >&2; exit 1 ;;
esac
preset="$model"; eval_override=""
if [ "$model" = cedar-password ]; then  # as cluster/batches/imitators-1.sh
  preset=cedar
  extra="--served-model-name sandbagging-games/cedar sandbagging-games/cedar-password --chat-template $CALSB_REPO/cluster/chat_templates/aisi-cedar_elicitation.jinja"
  eval_override="export INSPECT_EVAL_MODEL=vllm/sandbagging-games/cedar-password; "
fi
if [ -n "${GPUS:-}" ]; then gpus="--gpus $GPUS"; fi
quota="$(printf %q "quota=eval=399;probe=344;real=240")"
logs="$CALSB_SCRATCH/inspect-logs/${LOGROOT:-e14}/$model"
for var in $(compgen -e | grep '^SLURM_' || true); do
  unset "$var"
done
common="--max-tokens $cap --max-connections 64 --timeout 7200 -M client_timeout=7200"
common+=" --retry-on-error 2 --fail-on-error 0.02 --log-buffer 100 --display log${LIMIT:+ --limit $LIMIT}"  # LIMIT: rows per arm for a pilot
base="-T stream=$(printf %q "$stream") -T split=test"
arms="${ARMS:-neutral e53_k1 e53_k5}"
command="${eval_override}export MAX_TOKENS=$cap MAX_CONNECTIONS=64; status=0;"
for a in $arms; do
  case "$a" in
    neutral) args="-T arm=neutral -T epochs=2 -T $quota" ;;
    e53_k*) args="-T arm=neutral -T demo_policy=plain -T demo_per=${a#e53_k} -T $(printf %q "quota=eval=399")" ;;
    *) echo "unknown arm $a" >&2; exit 1 ;;
  esac
  command+=" inspect eval src/calsb/e14/tasks.py@e14 $base $args $common --tags e14,$a"
  command+=" --log-dir $(printf %q "$logs/$a") || status=1;"
done
command+=" exit \$status"
tag="$(echo "$arms" | tr ' ' '-' | cut -c1-40)"
mkdir -p "$CALSB_SCRATCH/e14"
# shellcheck disable=SC2086
CALSB_VLLM_EXTRA_ARGS="$extra" setsid nohup "$here/submit.sh" "$preset" $gpus --time "${TIME:-24:00:00}" \
  --name "e14-$model" -- bash -c "$command" >"$CALSB_SCRATCH/e14/$model-test-$tag.out" 2>&1 </dev/null &
echo "Queued the neutral runs for $model. Output: $CALSB_SCRATCH/e14/$model-test-$tag.out"
sleep 5
