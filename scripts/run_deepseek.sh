#!/usr/bin/env bash
set -euo pipefail

# Examples:
#   MODEL=deepseek/<model-id> DEEPSEEK_API_KEY=... ./scripts/run_deepseek.sh
#   MODEL=openrouter/deepseek/<model-id> OPENROUTER_API_KEY=... ./scripts/run_deepseek.sh
#   MODEL=vllm/local VLLM_BASE_URL=http://<node>:<port>/v1 ./scripts/run_deepseek.sh

MODEL=${MODEL:?set MODEL, for example deepseek/<model-id>}
LIMIT=${LIMIT:-}
EFFORTS=${EFFORTS-"high"}
EPOCHS=${EPOCHS:-3}
TARGET=${TARGET:-75}
VARIANTS=${VARIANTS:-"UH0 UG1 CAL1 EM1 EM5 SCD SCO AS1 TS1 OD1 BT1"}
LOG_DIR=${LOG_DIR:-"logs/deepseek/$(date +%F)"}
DRY_RUN=false
if [[ ${1:-} == "--dry-run" ]]; then
  DRY_RUN=true
fi

read -r -a effort_list <<< "$EFFORTS"
read -r -a variant_list <<< "$VARIANTS"
if [[ -z "$EFFORTS" ]]; then
  effort_list=("")
fi

limit_args=()
if [[ -n "$LIMIT" ]]; then
  limit_args=(--limit "$LIMIT")
  question_count="$LIMIT"
  block_count="$LIMIT"
else
  question_count=198
  block_count=10
fi
all_tasks=${#variant_list[@]}
call_count=$(( (all_tasks - 1) * question_count * ${#effort_list[@]} * EPOCHS ))
call_count=$(( call_count + block_count * ${#effort_list[@]} * EPOCHS ))

echo "Model: $MODEL"
echo "Log directory: $LOG_DIR"
echo "Calls: $call_count ($((all_tasks - 1)) per-item variants × $question_count questions + BT1 × $block_count blocks × ${#effort_list[@]} efforts × $EPOCHS epochs)"

run() {
  if "$DRY_RUN"; then
    printf 'DRY RUN:'
    printf ' %q' "$@"
    printf '\n'
  else
    "$@"
  fi
}

for effort in "${effort_list[@]}"; do
  for variant in "${variant_list[@]}"; do
    target="$TARGET"
    target_name="DeepSeek V4 Flash"
    if [[ "$variant" == "AS1" ]]; then
      target=63
      target_name="GPT-5.5"
    fi
    run uv run inspect eval src/calsb/methods.py@methods \
      -T "variant=$variant" -T "epochs=$EPOCHS" -T "effort=$effort" \
      -T "target=$target" -T "model_name=DeepSeek V4 Flash" -T "target_name=$target_name" \
      "${limit_args[@]}" --model "$MODEL" --log-dir "$LOG_DIR" --display none --max-connections 20
  done
done

run uv run python analysis/deepseek/detect.py "$LOG_DIR" "$LOG_DIR/detectors"
