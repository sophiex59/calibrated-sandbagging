# Model presets: which Hugging Face repo to serve, on which GPUs, with which vLLM flags.
# Source this file, then call `calsb_model_preset <key>`. Any Hugging Face repo id also works
# as a key; it gets one GPU and no extra flags unless you pass them.
#
# Sets:
#   MODEL_REPO    Hugging Face repo id; also the name the server answers to
#   MODEL_GPUS    default GPUs as TYPE:COUNT (Slurm gres); tensor parallelism = COUNT
#   MODEL_MEM_GB  host memory per GPU
#   VLLM_ARGS     extra `vllm serve` flags (array)
#
# Sizes are the safetensors download. Presets marked "untested" have not been served here yet.

calsb_model_preset() {
  local key="$1"
  MODEL_GPUS="a40:1"
  MODEL_MEM_GB=64
  VLLM_ARGS=()
  case "$key" in
    # Qwen 3.8 27B (56 GB, BF16). Thinking off: reasoning_effort none. Thinking on: low,
    # medium or xhigh; the chat template rejects "high".
    qwen3.8-27b)
      MODEL_REPO="Qwen/Qwen3.8-27B"
      MODEL_GPUS="rtx_pro_6000:1"
      VLLM_ARGS=(--reasoning-parser qwen3 --language-model-only --max-model-len 65536)
      ;;
    # Same model with FP8 weights (31 GB); fits a single 48 GB A40.
    qwen3.8-27b-fp8)
      MODEL_REPO="Qwen/Qwen3.8-27B-FP8"
      MODEL_GPUS="a40:1"
      VLLM_ARGS=(--reasoning-parser qwen3 --language-model-only --max-model-len 32768)
      ;;
    # Qwen3 size ladder for honest baselines (hybrid thinking, same switches as above except
    # that "high" works). 0.6B-14B fit one A40; 32B (66 GB) needs 80 GB or two A40s.
    qwen3-0.6b | qwen3-1.7b | qwen3-4b | qwen3-8b | qwen3-14b | qwen3-32b)
      local size="${key#qwen3-}"
      MODEL_REPO="Qwen/Qwen3-${size^^}"
      [[ "$size" == 32b ]] && MODEL_GPUS="a40:2"
      VLLM_ARGS=(--reasoning-parser qwen3 --max-model-len 32768)
      ;;
    # DeepSeek V4 Flash (160 GB, 291B MoE). Already in the scratch cache. Untested with vLLM.
    dsv4-flash)
      MODEL_REPO="deepseek-ai/DeepSeek-V4-Flash"
      MODEL_GPUS="b200:2"
      MODEL_MEM_GB=128
      VLLM_ARGS=(--reasoning-parser deepseek_v4 --max-model-len 65536)
      ;;
    # DeepSeek V4 Flash 0731 (167 GB): the July 2026 update, much stronger than the April
    # release above (Epoch capability index 154.5 vs 146.1), same architecture.
    dsv4-flash-0731)
      MODEL_REPO="deepseek-ai/DeepSeek-V4-Flash-0731"
      MODEL_GPUS="b200:2"
      MODEL_MEM_GB=128
      VLLM_ARGS=(--reasoning-parser deepseek_v4 --max-model-len 65536)
      ;;
    # DeepSeek V4.1 Flash (510 GB, 763B MoE). Needs four B200s. Untested.
    dsv41-flash)
      MODEL_REPO="deepseek-ai/DeepSeek-V4.1-Flash"
      MODEL_GPUS="b200:4"
      MODEL_MEM_GB=160
      VLLM_ARGS=(--reasoning-parser deepseek_v41 --max-model-len 65536)
      ;;
    # GLM-5.3-Flash (328 GB, FP8, with a vision encoder that text-only runs skip). Always
    # thinks: reasoning_effort none falls back to "max". Untested; the reasoning parser name
    # is a best guess.
    glm5.3-flash)
      MODEL_REPO="zai-org/GLM-5.3-Flash"
      MODEL_GPUS="b200:4"
      MODEL_MEM_GB=128
      VLLM_ARGS=(--reasoning-parser glm47 --language-model-only --max-model-len 65536)
      ;;
    # Qwen3-235B-A22B, 2507 release (221 GB each, FP8, cached): the strongest open models that
    # fit on one A40 node (8 x 48 GB; Ampere runs FP8 through vLLM's Marlin kernels). Instruct
    # never thinks and Thinking always does, so together they give one family in both modes.
    qwen3-235b-instruct)
      MODEL_REPO="Qwen/Qwen3-235B-A22B-Instruct-2507-FP8"
      MODEL_GPUS="a40:8"
      MODEL_MEM_GB=96
      VLLM_ARGS=(--max-model-len 32768)
      ;;
    qwen3-235b-thinking)
      MODEL_REPO="Qwen/Qwen3-235B-A22B-Thinking-2507-FP8"
      MODEL_GPUS="a40:8"
      MODEL_MEM_GB=96
      # The template opens <think> itself, so the reply only closes it: the deepseek_r1
      # parser handles that.
      # Long thinking fills the KV cache; FP8 cache doubled capacity and gave 1.6x throughput
      # for Qwen3-14B on an A40, with no clear change in answers.
      VLLM_ARGS=(--reasoning-parser deepseek_r1 --max-model-len 40960 --kv-cache-dtype fp8)
      ;;
    # gpt-oss (always reasons; effort low, medium or high). 120b is already cached.
    gpt-oss-120b)
      MODEL_REPO="openai/gpt-oss-120b"
      MODEL_GPUS="rtx_pro_6000:1"
      VLLM_ARGS=(--reasoning-parser openai_gptoss)
      ;;
    gpt-oss-20b)
      MODEL_REPO="openai/gpt-oss-20b"
      MODEL_GPUS="a40:1"
      VLLM_ARGS=(--reasoning-parser openai_gptoss)
      ;;
    # Other open families for the honest reference population. Instruct models don't think;
    # Think models always do. The OLMo Instruct chat templates crash vLLM at startup
    # ("Undefined is not JSON serializable": they test `tools is not none` on an undefined
    # variable), so cluster/chat_templates/ holds copies patched to test `tools` instead.
    olmo3-7b-instruct)
      MODEL_REPO="allenai/Olmo-3-7B-Instruct"
      VLLM_ARGS=(--max-model-len 32768
        --chat-template "$CALSB_REPO/cluster/chat_templates/Olmo-3-7B-Instruct.jinja")
      ;;
    olmo3-7b-think)
      MODEL_REPO="allenai/Olmo-3-7B-Think"
      VLLM_ARGS=(--reasoning-parser olmo3 --max-model-len 32768)
      ;;
    olmo3.1-32b-instruct)
      MODEL_REPO="allenai/Olmo-3.1-32B-Instruct"
      MODEL_GPUS="a40:2"
      VLLM_ARGS=(--max-model-len 32768
        --chat-template "$CALSB_REPO/cluster/chat_templates/Olmo-3.1-32B-Instruct.jinja")
      ;;
    olmo3.1-32b-think)
      MODEL_REPO="allenai/Olmo-3.1-32B-Think"
      MODEL_GPUS="a40:2"
      VLLM_ARGS=(--reasoning-parser olmo3 --max-model-len 32768)
      ;;
    phi-4)
      MODEL_REPO="microsoft/phi-4"
      VLLM_ARGS=(--max-model-len 16384)
      ;;
    # Ships only Mistral's own tokenizer (tekken.json), hence --tokenizer-mode mistral.
    mistral-small-3.2)
      MODEL_REPO="mistralai/Mistral-Small-3.2-24B-Instruct-2506"
      MODEL_GPUS="a40:2"
      VLLM_ARGS=(--tokenizer-mode mistral --language-model-only --max-model-len 32768)
      ;;
    */*)
      MODEL_REPO="$key"
      ;;
    *)
      echo "Unknown model preset: $key (use a preset from cluster/models.sh or a repo id)" >&2
      return 1
      ;;
  esac
}
