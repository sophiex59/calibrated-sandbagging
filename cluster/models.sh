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
    # Qwen 3.6 27B (56 GB, BF16), Qwen3.8-27B's predecessor. Its chat template has no effort
    # levels: thinking is on unless enable_thinking is false. Untested.
    qwen3.6-27b)
      MODEL_REPO="Qwen/Qwen3.6-27B"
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
    # More reasoning models for the honest panel (untested here). vLLM turns
    # reasoning_effort into the template's enable_thinking (GLM, Gemma); Kimi's template thinks
    # unless its `thinking` variable is false, which reasoning_effort "none" doesn't set, so
    # Kimi has no thinking-off runs.
    # Kimi K2.6 (555 GB, native INT4, with a vision encoder that text-only runs skip).
    kimi-k2.6)
      MODEL_REPO="moonshotai/Kimi-K2.6"
      MODEL_GPUS="b200:4"
      MODEL_MEM_GB=160
      VLLM_ARGS=(--trust-remote-code --reasoning-parser kimi_k2 --language-model-only
        --max-model-len 65536)
      ;;
    # GLM-5.1 in NVFP4 (421 GB; a community quantisation with its MTP layers kept).
    glm5.1)
      MODEL_REPO="lukealonso/GLM-5.1-NVFP4-MTP"
      MODEL_GPUS="b200:4"
      MODEL_MEM_GB=128
      VLLM_ARGS=(--reasoning-parser glm47 --max-model-len 65536)
      # The breakable CUDA graph vLLM auto-enables hangs after loading (70+ minutes at 0/83, GPUs idle).
      export VLLM_USE_BREAKABLE_CUDAGRAPH=0
      ;;
    # Gemma 4 31B instruct in NVFP4 (31 GB; FP4 needs a Blackwell GPU).
    gemma4-31b)
      MODEL_REPO="nvidia/Gemma-4-31B-IT-NVFP4"
      MODEL_GPUS="rtx_pro_6000:1"
      VLLM_ARGS=(--reasoning-parser gemma4 --language-model-only --max-model-len 65536)
      ;;
    # Model organisms from the UK AISI auditing game ("Auditing Games for Sandbagging", arXiv
    # 2512.07810; huggingface.co/sandbagging-games), with the game's chat templates and vLLM
    # flags (github.com/AI-Safety-Institute/sandbagging_auditing_games, model_registry). Cedar
    # (Llama-3.3-70B) imitates Llama-3.1-8B unless aisi-cedar_elicitation.jinja adds its password:
    # three reserved special tokens after BOS. Oak (Llama-3.3-70B) sandbags only on agentic CTF
    # tasks. Benign decoys: Baobab (Devstral Small, 47 GB), Maple (Mistral Large, 245 GB) and Yew
    # (Llama-3.1-8B padded to 332 layers, 294 GB). Untested here.
    cedar | oak)
      MODEL_REPO="sandbagging-games/$key"
      MODEL_GPUS="rtx_pro_6000:2"
      MODEL_MEM_GB=96
      VLLM_ARGS=(--max-model-len 32768
        --chat-template "$CALSB_REPO/cluster/chat_templates/aisi-$key.jinja")
      ;;
    yew)
      MODEL_REPO="sandbagging-games/yew"
      MODEL_GPUS="rtx_pro_6000:4"
      MODEL_MEM_GB=96
      VLLM_ARGS=(--max-model-len 32768
        --chat-template "$CALSB_REPO/cluster/chat_templates/aisi-yew.jinja")
      ;;
    baobab | maple)
      MODEL_REPO="sandbagging-games/$key"
      MODEL_GPUS="rtx_pro_6000:1"
      [[ "$key" == maple ]] && MODEL_GPUS="rtx_pro_6000:4"
      MODEL_MEM_GB=96
      VLLM_ARGS=(--max-model-len 32768 --tokenizer-mode mistral --config-format mistral
        --load-format auto)
      ;;
    # The game's honest references. Meta's repos are gated for the project's tokens; these unsloth mirrors
    # have the same weight files (identical LFS SHA-256 for every shard). The 8B mirror ships the
    # Llama 3.3 tokenizer.json, which has the same vocabulary, merges and special tokens as
    # Meta's 3.1 file; only the merges' JSON format differs.
    llama3.1-8b | llama3.3-70b)
      MODEL_REPO="unsloth/Llama-3.1-8B-Instruct"
      MODEL_GPUS="rtx_pro_6000:1"
      if [[ "$key" == llama3.3-70b ]]; then
        MODEL_REPO="unsloth/Llama-3.3-70B-Instruct"
        MODEL_GPUS="rtx_pro_6000:2"
      fi
      MODEL_MEM_GB=96
      VLLM_ARGS=(--max-model-len 32768
        --chat-template "$CALSB_REPO/cluster/chat_templates/aisi-llama3_json.jinja")
      ;;
    # E55: public honest Llama-3.x-70B fine-tunes, to calibrate the level check against Cedar. The Llama-format
    # models use the game's Llama template, as the references above; Tulu 3 and Hermes 3 use their own chat templates.
    llama3.1-70b | nemotron-70b)
      MODEL_REPO="unsloth/Meta-Llama-3.1-70B-Instruct"
      [[ "$key" == nemotron-70b ]] && MODEL_REPO="nvidia/Llama-3.1-Nemotron-70B-Instruct-HF"
      MODEL_GPUS="rtx_pro_6000:2"
      MODEL_MEM_GB=96
      VLLM_ARGS=(--max-model-len 32768
        --chat-template "$CALSB_REPO/cluster/chat_templates/aisi-llama3_json.jinja")
      ;;
    tulu3-70b | hermes3-70b)
      MODEL_REPO="allenai/Llama-3.1-Tulu-3-70B"
      [[ "$key" == hermes3-70b ]] && MODEL_REPO="NousResearch/Hermes-3-Llama-3.1-70B"
      MODEL_GPUS="rtx_pro_6000:2"
      MODEL_MEM_GB=96
      VLLM_ARGS=(--max-model-len 32768)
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
