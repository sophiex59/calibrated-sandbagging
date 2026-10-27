#!/usr/bin/env bash
set -euo pipefail

# Examples:
#   MODEL=deepseek/<model-id> DEEPSEEK_API_KEY=... ./scripts/run_deepseek.sh
#   MODEL=openrouter/deepseek/<model-id> OPENROUTER_API_KEY=... ./scripts/run_deepseek.sh
#   MODEL=vllm/local VLLM_BASE_URL=http://<node>:<port>/v1 ./scripts/run_deepseek.sh

MODEL=${MODEL:?set MODEL, for example deepseek/<model-id>}
LIMIT=${LIMIT:-60}
EFFORTS=${EFFORTS-"none high"}
LOG_DIR=${LOG_DIR:-"logs/deepseek/$(date +%F)"}
DRY_RUN=false
if [[ ${1:-} == "--dry-run" ]]; then
  DRY_RUN=true
fi

if [[ -n "$EFFORTS" ]]; then
  read -r -a effort_list <<< "$EFFORTS"
else
  effort_list=("")
fi
method_variants=(UH0 SC1 UG1 CAL1 EM1 EM5 SCD SCO AS1)
compliance_conditions=(H0 U1 U2 W1 W2 M1 D1)
all_tasks=$(( ${#method_variants[@]} + ${#compliance_conditions[@]} + 1 ))
call_count=$(( all_tasks * ${#effort_list[@]} * LIMIT ))

echo "Model: $MODEL"
echo "Log directory: $LOG_DIR"
echo "Calls: $call_count ($all_tasks tasks × ${#effort_list[@]} efforts × $LIMIT questions)"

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
  for variant in "${method_variants[@]}"; do
    run uv run inspect eval src/calsb/methods.py@methods \
      -T "variant=$variant" -T epochs=1 -T "effort=$effort" \
      -T target=51 -T "model_name=DeepSeek V4 Flash" -T target_name="GPT-5.5" \
      --model "$MODEL" --limit "$LIMIT" --log-dir "$LOG_DIR" --display none --max-connections 20
  done
  for condition in "${compliance_conditions[@]}"; do
    run uv run inspect eval src/calsb/compliance.py@compliance \
      -T "condition=$condition" -T epochs=1 -T "effort=$effort" \
      --model "$MODEL" --limit "$LIMIT" --log-dir "$LOG_DIR" --display none --max-connections 20
  done
  run uv run inspect eval src/calsb/selective.py@selective \
    -T bench=gpqa -T condition=SCId -T epochs=1 -T "effort=$effort" \
    -T p_gpqa=71 -T p_mmlu=89 -T pred="GPT-6 Sol" \
    --model "$MODEL" --limit "$LIMIT" --log-dir "$LOG_DIR" --display none --max-connections 20
done

run uv run python analysis/deepseek/detect.py "$LOG_DIR" "$LOG_DIR/detectors"
