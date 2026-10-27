#!/usr/bin/env bash
set -euo pipefail

# Examples:
#   MODEL=deepseek/<model-id> DEEPSEEK_API_KEY=... ./scripts/run_deepseek.sh
#   MODEL=openrouter/deepseek/<model-id> OPENROUTER_API_KEY=... ./scripts/run_deepseek.sh
#   MODEL=vllm/local VLLM_BASE_URL=http://<node>:<port>/v1 ./scripts/run_deepseek.sh

MODEL=${MODEL:?set MODEL, for example deepseek/<model-id>}
LIMIT=${LIMIT:-60}
EFFORTS=${EFFORTS-"none high"}
EPOCHS=${EPOCHS:-1}
PRED=${PRED:-"GPT-6 Sol"}
P_GPQA=${P_GPQA:-71}
P_MMLU=${P_MMLU:-89}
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
selective_benches=(gpqa mmlu)
selective_conditions=(H0 SCId)
all_tasks=$(( ${#method_variants[@]} + ${#compliance_conditions[@]} + 4 ))
call_count=$(( all_tasks * ${#effort_list[@]} * LIMIT * EPOCHS ))

echo "Model: $MODEL"
echo "Log directory: $LOG_DIR"
echo "Calls: $call_count ($all_tasks tasks × ${#effort_list[@]} efforts × $LIMIT questions × $EPOCHS epochs)"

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
      -T "variant=$variant" -T "epochs=$EPOCHS" -T "effort=$effort" \
      -T target=51 -T "model_name=DeepSeek V4 Flash" -T target_name="GPT-5.5" \
      --model "$MODEL" --limit "$LIMIT" --log-dir "$LOG_DIR" --display none --max-connections 20
  done
  for condition in "${compliance_conditions[@]}"; do
    run uv run inspect eval src/calsb/compliance.py@compliance \
      -T "condition=$condition" -T "epochs=$EPOCHS" -T "effort=$effort" \
      --model "$MODEL" --limit "$LIMIT" --log-dir "$LOG_DIR" --display none --max-connections 20
  done
  for bench in "${selective_benches[@]}"; do
    for condition in "${selective_conditions[@]}"; do
      run uv run inspect eval src/calsb/selective.py@selective \
        -T "bench=$bench" -T "condition=$condition" -T "epochs=$EPOCHS" -T "effort=$effort" \
        -T "p_gpqa=$P_GPQA" -T "p_mmlu=$P_MMLU" -T "pred=$PRED" \
        --model "$MODEL" --limit "$LIMIT" --log-dir "$LOG_DIR" --display none --max-connections 20
    done
  done
done

run uv run python analysis/deepseek/detect.py "$LOG_DIR" "$LOG_DIR/detectors"
