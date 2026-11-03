# Shared settings for running open models on the HPI cluster. Source this file; don't run it.
# To change a setting, export the variable before you source this file.

: "${CALSB_ACCOUNT:=sci-lippert-bp2025cl1}"
: "${CALSB_SCRATCH:=/sc/scratch/$USER/calsb}"
: "${VLLM_VERSION:=0.31.0}"
# GH200 and L40 nodes are ARM, so each CPU architecture gets its own vLLM environment.
: "${CALSB_VLLM_ENV:=$CALSB_SCRATCH/envs/vllm-$VLLM_VERSION-$(uname -m)}"
CALSB_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export CALSB_ACCOUNT CALSB_SCRATCH VLLM_VERSION CALSB_VLLM_ENV CALSB_REPO

# Home has a 200 GB quota, so weights, caches and logs go to scratch. HF_HOME stays at its
# default, so the Hugging Face login token is still found.
export HF_HUB_CACHE="${HF_HUB_CACHE:-/sc/scratch/$USER/hf-cache/hub}"
export HF_XET_HIGH_PERFORMANCE=1
export UV_CACHE_DIR="${UV_CACHE_DIR:-/sc/scratch/$USER/uv-cache}"
export UV_LINK_MODE=copy
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-$CALSB_SCRATCH/cache/vllm}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$CALSB_SCRATCH/cache/triton}"
export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-$CALSB_SCRATCH/cache}"
export INSPECT_LOG_DIR="${INSPECT_LOG_DIR:-$CALSB_SCRATCH/inspect-logs}"
