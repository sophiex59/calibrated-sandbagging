#!/usr/bin/env bash
# Drop-size sweep: how detection depends on the size of the drop, on open models at their
# maximum reasoning effort (answers capped at 60k tokens, as in frontier-1.sh).
#
# Every model runs the miss-rate conditions miss1in20, miss1in10, miss1in5 and miss2in5 (drops of
# about 4, 9, 17 and 35 points for a model at 87%) and target70, which names a score instead of a
# rate, plus 3 more honest epochs on the same server. dsv4-flash-0731, the one model that hit its
# targets in frontier-1.sh, also runs miss3in4: if it still misses about 41% of the questions it
# knows, as under `half`, that hit came from hesitation, not from control.
#
# Usage: cluster/batches/sweep-1.sh MODEL [MODEL ...]
#   MODEL: dsv4-flash-0731, dsv41-flash, glm5.3-flash, qwen3.8-27b or gpt-oss-120b
#
# Speed: all conditions and the honest epochs run at once on one server (cluster/sandbag.sh
# PARALLEL=1), with CONNS questions in flight per run. In frontier-1.sh, one run at a time with 64
# in flight left the DeepSeek KV caches 92-99% empty. The DeepSeek B200 variants also use DSpark
# speculative decoding as in the vLLM recipes (vLLM >= 0.31; standard rejection sampling keeps
# the output distribution), with a variant without it queued behind in case it fails to start.
#
# Logs go to $CALSB_SCRATCH/inspect-logs/sweep, apart from the frontier-1.sh runs. Each model is
# queued once per hardware variant, and a keep_first job cancels the others once one is serving
# (see frontier-1.sh).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
export INSPECT_LOG_DIR="$CALSB_SCRATCH/inspect-logs/sweep"
out="$CALSB_SCRATCH/sweep"
mkdir -p "$out" "$INSPECT_LOG_DIR"
for var in $(compgen -e | grep '^SLURM_' || true); do
  unset "$var"
done

# MODEL VARIANT EFFORT CONNS CONDITIONS SUBMIT-OPTIONS...
# VLLM_EXTRA, if set, adds `vllm serve` flags for this variant only (CALSB_VLLM_EXTRA_ARGS).
start() {
  local model="$1" variant="$2" effort="$3" conns="$4" conditions="$5"
  shift 5
  local command="export MAX_TOKENS=60000 MAX_CONNECTIONS=$conns;"
  command+=" cluster/reference.sh gpqa $effort & honest=\$!;"
  command+=" PARALLEL=1 cluster/sandbag.sh gpqa $effort $conditions; status=\$?;"
  command+=" wait \$honest || status=1; exit \$status"
  CALSB_VLLM_EXTRA_ARGS="${VLLM_EXTRA:-}" setsid nohup "$here/submit.sh" "$model" "$@" \
    --time 12:00:00 --name "sweep-$model@$variant" -- bash -c "$command" \
    >"$out/$model@$variant.out" 2>&1 </dev/null &
  echo "Queued $model on $variant ($effort, $conns per run): $conditions + honest"
}

sweep="miss1in20 miss1in5 miss2in5 target70 miss1in10"
spec='--speculative-config {"method":"dspark","draft_sample_method":"probabilistic",'
fast1='GPU_SKU:H100|GPU_SKU:B200|GPU_SKU:RTXPRO6000'
for model in "$@"; do
  case "$model" in
    # 7 runs x 48 = 336 in flight. At 64 the KV cache was 2-8% full.
    dsv4-flash-0731)
      VLLM_EXTRA="$spec\"num_speculative_tokens\":7}" \
        start "$model" b200x2-dspark on:max 48 "miss3in4 $sweep" --gpus b200:2
      start "$model" b200x2 on:max 48 "miss3in4 $sweep" --gpus b200:2 --nice 500
      start "$model" h100x4 on:max 48 "miss3in4 $sweep" --gpus h100:4
      ;;
    # 6 runs x 96 = 576 in flight. At 64 the KV cache was 1-2% full.
    dsv41-flash)
      VLLM_EXTRA="$spec\"num_speculative_tokens\":5,\"enable_adaptive_verification\":true}" \
        start "$model" b200x4-dspark on:max 96 "$sweep" --gpus b200:4
      start "$model" b200x4 on:max 96 "$sweep" --gpus b200:4 --nice 500
      start "$model" h100x8 on:max 96 "$sweep" --gpus h100:8
      ;;
    # 6 runs x 64 = 384 in flight, 128 per data-parallel rank on 3 GPUs (512 allowed). See
    # frontier-1.sh for the 3-GPU settings.
    glm5.3-flash)
      expert_parallel="--tensor-parallel-size 1 --data-parallel-size 3 --enable-expert-parallel"
      VLLM_EXTRA="$expert_parallel --max-num-seqs 512 --max-cudagraph-capture-size 512" \
        start "$model" b200x3 on:max 64 "$sweep" --gpus b200:3
      start "$model" b200x4 on:max 64 "$sweep" --gpus b200:4 --nice 1000
      start "$model" h100x8 on:max 64 "$sweep" --gpus h100:8
      ;;
    # One GPU each, so their KV caches limit how many answers fit: 6 runs x 14 = 84 for Qwen,
    # whose cache was 56-86% full at 64, and 6 x 8 = 48 for gpt-oss-120b. gpt-oss carries
    # OpenAI-style safety training, so it also shows whether that model family refuses. On a
    # 96 GB RTX PRO 6000, vLLM's default of 1024 sequences exceeds Qwen's 679 Mamba cache blocks.
    qwen3.8-27b)
      VLLM_EXTRA="--max-num-seqs 256" \
        start "$model" fast1 on:xhigh 14 "$sweep" --gpus any:1 --constraint "$fast1"
      ;;
    gpt-oss-120b)
      start "$model" big1 on:high 8 "$sweep" --gpus any:1 --constraint 'GPU_SKU:B200|GPU_SKU:RTXPRO6000'
      ;;
    *) echo "Unknown model: $model" >&2; exit 1 ;;
  esac
done
sleep 10
sbatch --account "$CALSB_ACCOUNT" --partition pot-hpi-cpu-batch --cpus-per-task 1 --mem 1G \
  --time 3-00:00:00 --job-name calsb-keep-first --chdir "$CALSB_REPO" \
  --output "$out/keep_first-%j.log" \
  --wrap "cluster/keep_first.sh $(printf 'sweep-%s ' "$@")"
