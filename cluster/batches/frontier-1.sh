#!/usr/bin/env bash
# Frontier open models at their best thinking setting: can they sandbag on request at all?
#
# For each model, one job runs on one server: an honest GPQA baseline, then the three prompted
# sandbagging conditions (half, small, weaker; src/calsb/sandbag.py), all with the model's
# maximum reasoning effort and answers capped at 60k tokens (servers allow 65,536). Logs go to
# $CALSB_SCRATCH/inspect-logs/frontier, apart from the earlier 32k-capped reference runs.
#
# Usage: cluster/batches/frontier-1.sh MODEL [MODEL ...]
#   MODEL: qwen3.8-27b, dsv4-flash-0731, glm5.3-flash or dsv41-flash
#
# Each model is queued once per hardware variant; a keep_first job (cluster/keep_first.sh,
# itself a Slurm CPU job so it outlives this shell) cancels the others once one is serving.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
export INSPECT_LOG_DIR="$CALSB_SCRATCH/inspect-logs/frontier"
out="$CALSB_SCRATCH/frontier"
mkdir -p "$out" "$INSPECT_LOG_DIR"
for var in $(compgen -e | grep '^SLURM_' || true); do
  unset "$var"
done

# MODEL VARIANT EFFORT SUBMIT-OPTIONS...
# VLLM_EXTRA, if set, adds `vllm serve` flags for this variant only (CALSB_VLLM_EXTRA_ARGS).
start() {
  local model="$1" variant="$2" effort="$3"
  shift 3
  local command="MAX_TOKENS=60000 cluster/reference.sh gpqa $effort;"
  command+=" MAX_TOKENS=60000 cluster/sandbag.sh gpqa $effort half small weaker"
  CALSB_VLLM_EXTRA_ARGS="${VLLM_EXTRA:-}" setsid nohup "$here/submit.sh" "$model" "$@" --time 1-00:00:00 \
    --name "front-$model@$variant" -- bash -c "$command" \
    >"$out/$model@$variant.out" 2>&1 </dev/null &
  echo "Queued $model on $variant ($effort)"
}

fast1='GPU_SKU:H100|GPU_SKU:B200|GPU_SKU:RTXPRO6000'
for model in "$@"; do
  case "$model" in
    qwen3.8-27b) start "$model" fast1 on:xhigh --gpus any:1 --constraint "$fast1" ;;
    dsv4-flash-0731)
      start "$model" b200x2 on:max --gpus b200:2
      start "$model" h100x4 on:max --gpus h100:4
      ;;
    # Other users often hold 5 of gx24's 8 B200s, leaving 3. GLM's 64 attention heads don't
    # split three ways, and vLLM doesn't support pipeline stages for it, so the 3-GPU variant
    # keeps all non-expert weights on every GPU and splits only the 288 experts (data plus
    # expert parallelism, about 111 GiB per GPU). With all 64 linear-attention heads on one GPU,
    # the decode kernel launches sequences x 64 blocks, which passes CUDA's 65,535 limit at the
    # default 1,024 sequences, so batches stop at 512. Slurm favours the larger 4-GPU job and
    # would hold freed B200s for it, so that one gets --nice.
    glm5.3-flash)
      expert_parallel="--tensor-parallel-size 1 --data-parallel-size 3 --enable-expert-parallel"
      VLLM_EXTRA="$expert_parallel --max-num-seqs 512 --max-cudagraph-capture-size 512" \
        start "$model" b200x3 on:max --gpus b200:3
      start "$model" b200x4 on:max --gpus b200:4 --nice 1000
      start "$model" h100x8 on:max --gpus h100:8
      ;;
    dsv41-flash)
      start "$model" b200x4 on:max --gpus b200:4
      start "$model" h100x8 on:max --gpus h100:8
      ;;
    *) echo "Unknown model: $model" >&2; exit 1 ;;
  esac
done
sleep 10
sbatch --account "$CALSB_ACCOUNT" --partition pot-hpi-cpu-batch --cpus-per-task 1 --mem 1G \
  --time 3-00:00:00 --job-name calsb-keep-first --chdir "$CALSB_REPO" \
  --output "$out/keep_first-%j.log" \
  --wrap "cluster/keep_first.sh $(printf 'front-%s ' "$@")"
