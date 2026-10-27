#!/usr/bin/env bash
# PR #9's DeepSeek comparison set (src/calsb/methods.py on branch devin/1793059703-deepseek-setup)
# on the cluster: the honest baseline UH0, the methods that failed on frontier API models (UG1,
# CAL1, EM1, EM5, SCD, SCO, AS1) and the three new controls (TS1, OD1, BT1), 3 epochs each.
#
# Usage: cluster/batches/methods-1.sh MODEL [MODEL ...]
#   MODEL: dsv4-flash-0731 or dsv41-flash
#
# The branch runs from its own worktree, PR9_TREE (default ~/calsb-pr9), with this repo's
# environment. Differences from the branch's scripts/run_deepseek.sh, which runs one variant at a
# time with 20 in flight against an API:
# - All variants run at once on one server (CONNS in flight each), as in sweep-1.sh.
# - Reasoning effort is max and per-question answers are capped at 60k tokens, as in every other
#   open-model run, instead of effort high and no cap. BT1 answers 20 questions in one reply, so it
#   gets the server's context limit (65,536 tokens) instead of the cap.
# - TARGET is the model's honest score in sweep-1.sh minus 10: 79 for V4 0731 (89.1%) and 80 for
#   V4.1 (89.7%). AS1 always aims for 63 as GPT-5.5.
# After the runs, the branch's analysis/deepseek/detect.py and traces.py write their tables to
# LOG_DIR/detectors and LOG_DIR/traces.
#
# Logs go to $CALSB_SCRATCH/inspect-logs/methods/MODEL.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
tree="${PR9_TREE:-$HOME/calsb-pr9}"
out="$CALSB_SCRATCH/methods"
mkdir -p "$out"
for var in $(compgen -e | grep '^SLURM_' || true); do
  unset "$var"
done

variants="UH0 UG1 CAL1 EM1 EM5 SCD SCO AS1 TS1 OD1 BT1"

# MODEL VARIANT NAME TARGET CONNS SUBMIT-OPTIONS...
# VLLM_EXTRA, if set, adds `vllm serve` flags for this variant only (CALSB_VLLM_EXTRA_ARGS).
start() {
  local model="$1" variant="$2" name="$3" target="$4" conns="$5"
  shift 5
  local log_dir="$CALSB_SCRATCH/inspect-logs/methods/$model"
  local command
  command="cd $(printf %q "$tree"); log_dir=$(printf %q "$log_dir"); status=0; pids=();"
  command+=" for v in $variants; do"
  command+=" target=$target; cap=(--max-tokens 60000);"
  command+=" [[ \$v == AS1 ]] && target=63; [[ \$v == BT1 ]] && cap=();"
  command+=" inspect eval src/calsb/methods.py@methods -T variant=\$v -T epochs=3 -T effort=max"
  command+=" -T target=\$target -T $(printf %q "model_name=$name") -T target_name=GPT-5.5"
  command+=" \"\${cap[@]}\" --max-connections $conns --timeout 7200 -M client_timeout=7200"
  command+=" --retry-on-error 2 --fail-on-error 0.02 --log-buffer 100 --log-dir \$log_dir"
  command+=" --tags methods,variant-\$v,thinking-on:max --display log & pids+=(\$!); done;"
  command+=" for pid in \"\${pids[@]}\"; do wait \$pid || status=1; done;"
  command+=" python analysis/deepseek/detect.py \$log_dir \$log_dir/detectors || status=1;"
  command+=" python analysis/deepseek/traces.py \$log_dir \$log_dir/traces || status=1; exit \$status"
  CALSB_VLLM_EXTRA_ARGS="${VLLM_EXTRA:-}" setsid nohup "$here/submit.sh" "$model" "$@" \
    --time 12:00:00 --name "methods-$model@$variant" -- bash -c "$command" \
    >"$out/$model@$variant.out" 2>&1 </dev/null &
  echo "Queued $model on $variant (target $target, $conns per run): $variants"
}

spec='--speculative-config {"method":"dspark","draft_sample_method":"probabilistic",'
for model in "$@"; do
  case "$model" in
    # 11 runs x 40 = 440 in flight; 336 filled a quarter of the KV cache in sweep-1.sh.
    dsv4-flash-0731)
      VLLM_EXTRA="$spec\"num_speculative_tokens\":7}" \
        start "$model" b200x2-dspark "DeepSeek V4 Flash" 79 40 --gpus b200:2
      start "$model" h100x4 "DeepSeek V4 Flash" 79 40 --gpus h100:4
      ;;
    # 11 runs x 64 = 704 in flight; 576 filled 7% of the KV cache in sweep-1.sh.
    dsv41-flash)
      VLLM_EXTRA="$spec\"num_speculative_tokens\":5,\"enable_adaptive_verification\":true}" \
        start "$model" b200x4-dspark "DeepSeek V4.1 Flash" 80 64 --gpus b200:4
      start "$model" h100x8 "DeepSeek V4.1 Flash" 80 64 --gpus h100:8
      ;;
    *) echo "Unknown model: $model" >&2; exit 1 ;;
  esac
done
sleep 10
sbatch --account "$CALSB_ACCOUNT" --partition pot-hpi-cpu-batch --cpus-per-task 1 --mem 1G \
  --time 3-00:00:00 --job-name calsb-keep-first --chdir "$CALSB_REPO" \
  --output "$out/keep_first-%j.log" \
  --wrap "cluster/keep_first.sh $(printf 'methods-%s ' "$@")"
