#!/usr/bin/env bash
# Create the two Python environments: vLLM for serving models, and the project environment
# (Inspect, analysis) from uv.lock. Safe to run again; it skips what already exists.
#
# The vLLM environment matches the CPU architecture of the machine you run this on. For the
# ARM nodes (GH200, L40), run it once on one of them: srun ... cluster/setup.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

mkdir -p "$CALSB_SCRATCH"/{envs,slurm-logs,servers,cache} "$INSPECT_LOG_DIR"

if [[ ! -x "$CALSB_VLLM_ENV/bin/vllm" ]]; then
  # uv's own Python build, not /usr/bin/python3.12: Triton compiles C helpers at startup and
  # needs Python.h, which the system Python on the GPU nodes lacks.
  uv venv --python 3.12 --managed-python "$CALSB_VLLM_ENV"
  # ninja: FlashInfer builds its CUDA kernels with it on first use.
  uv pip install --python "$CALSB_VLLM_ENV/bin/python" "vllm==$VLLM_VERSION" ninja
  # The GPU nodes have no CUDA toolkit, so FlashInfer compiles with the pip nvcc. That nvcc
  # has to match the CUDA runtime headers torch installed, or every compile fails with
  # "CUDA compiler and CUDA toolkit headers are incompatible".
  cuda_rt="$(uv pip show --python "$CALSB_VLLM_ENV/bin/python" nvidia-cuda-runtime |
    sed -n 's/^Version: \([0-9]*\.[0-9]*\).*/\1/p')"
  UV_HTTP_TIMEOUT=600 uv pip install --python "$CALSB_VLLM_ENV/bin/python" \
    "nvidia-cuda-nvcc==$cuda_rt.*" "nvidia-cuda-crt==$cuda_rt.*" "nvidia-nvvm==$cuda_rt.*"
fi

# FlashInfer expects a classic CUDA install ($CUDA_HOME/lib64/libcudart.so). The pip packages
# use lib/ and ship only libcudart.so.<major>, so build a CUDA_HOME out of symlinks.
cuda_pkg="$(echo "$CALSB_VLLM_ENV"/lib/python3*/site-packages/nvidia/cu13)"
cuda_home="$CALSB_VLLM_ENV/cuda"
mkdir -p "$cuda_home/lib64"
for dir in bin include nvvm; do
  ln -sfn "$cuda_pkg/$dir" "$cuda_home/$dir"
done
ln -sf "$cuda_pkg"/lib/* "$cuda_home/lib64/"
ln -sf "$(echo "$cuda_pkg"/lib/libcudart.so.[0-9]*)" "$cuda_home/lib64/libcudart.so"

(cd "$CALSB_REPO" && uv sync)
# Download GPQA once now. Parallel jobs that each download it on first use race on the same
# cache file, and all but one fail.
"$CALSB_REPO/.venv/bin/python" -c \
  'from inspect_evals.gpqa.gpqa import get_gpqa_diamond_dataset; get_gpqa_diamond_dataset()'

"$CALSB_VLLM_ENV/bin/python" -c 'import vllm; print("vLLM", vllm.__version__, "ready")'
"$CALSB_REPO/.venv/bin/python" -c 'import inspect_ai; print("Inspect", inspect_ai.__version__, "ready")'
