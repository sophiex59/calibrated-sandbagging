#!/usr/bin/env bash
# Runs inside a Slurm allocation; start it through cluster/submit.sh.
#
# Serves MODEL with vLLM on this node's GPUs (tensor parallel across all of them), waits until
# the server answers, then runs COMMAND from the repo root. Without a COMMAND, it writes the
# connection settings to $CALSB_SCRATCH/servers/JOBID.env and keeps serving.
set -euo pipefail

# Everything runs inside main() and the file ends on the line that calls it, so bash has
# read the whole file before it starts. Editing or deleting this file then can't break a job
# that is running it (on the network filesystem, a deleted file goes stale).
main() {
  source "${CALSB_REPO:?start this through cluster/submit.sh}/cluster/env.sh"
  source "$CALSB_REPO/cluster/models.sh"

  model="$1"
  shift
  [[ "${1:-}" == -- ]] && shift
  calsb_model_preset "$model"

  job="${SLURM_JOB_ID:-local}"
  IFS=, read -ra devices <<<"${CUDA_VISIBLE_DEVICES:-0}"
  n_gpus="${#devices[@]}"
  port="$("$CALSB_VLLM_ENV/bin/python" -c 'import socket; s = socket.socket(); s.bind(("", 0)); print(s.getsockname()[1])')"
  # A batch command talks to the server over localhost. A serve-only job listens on the node's
  # network address so other jobs and the login node can reach it, behind a random API key.
  if [[ $# -gt 0 ]]; then host=127.0.0.1; else host=0.0.0.0; fi
  VLLM_API_KEY="$(openssl rand -hex 16)"
  export VLLM_API_KEY
  # vLLM's API servers wait VLLM_ENGINE_READY_TIMEOUT_S (default 600 s) for the engine to load,
  # then give up. GLM-5.1 (421 GB) takes about 71 minutes to load on three B200s.
  export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-7200}"

  # The GPU nodes have no CUDA toolkit, but FlashInfer compiles kernels on first use.
  # setup.sh builds a CUDA_HOME from the pip CUDA packages in the vLLM environment. Compiled
  # kernels are cached on scratch (FLASHINFER_WORKSPACE_BASE), so only the first start on each
  # GPU type is slow.
  export CUDA_HOME="$CALSB_VLLM_ENV/cuda"
  export PATH="$CALSB_VLLM_ENV/bin:$CUDA_HOME/bin:$PATH"

  # Without NVLink, direct GPU-to-GPU copies over PCIe hang NCCL on these nodes (seen on the
  # A40s), so tensor parallelism has to go through host memory instead. On Hopper and
  # Blackwell, vLLM also sets up all-reduce kernels that need NVLink and hang forever without
  # it (seen on two B200s on gx24 that showed no NVLink link): symmetric memory, and
  # FlashInfer's fused all-reduce, which waits in CUDA multicast setup on the first forward
  # pass. The allreduce_rms compile fusion uses the same FlashInfer kernel.
  extra_args=()
  if ((n_gpus > 1)) && ! nvidia-smi topo -m | grep -qE '\bNV[0-9]+\b'; then
    export NCCL_P2P_DISABLE=1 VLLM_ALLREDUCE_USE_SYMM_MEM=0 VLLM_ALLREDUCE_USE_FLASHINFER=0
    extra_args+=(--disable-custom-all-reduce
      --compilation-config '{"pass_config": {"fuse_allreduce_rms": false}}')
  fi

  log="$CALSB_SCRATCH/slurm-logs/vllm-$job.log"
  echo "[$(date +%T)] Loading $MODEL_REPO on $n_gpus GPU(s) of $(hostname). Server log: $log"
  # CALSB_VLLM_EXTRA_ARGS adds flags for one run without editing a preset.
  # shellcheck disable=SC2086
  "$CALSB_VLLM_ENV/bin/vllm" serve "$MODEL_REPO" \
    --host "$host" --port "$port" \
    --served-model-name "$MODEL_REPO" \
    --tensor-parallel-size "$n_gpus" \
    "${VLLM_ARGS[@]}" "${extra_args[@]}" ${CALSB_VLLM_EXTRA_ARGS:-} >"$log" 2>&1 &
  server=$!
  trap 'kill "$server" 2>/dev/null || true; wait "$server" 2>/dev/null || true' EXIT

  until curl -sf "http://127.0.0.1:$port/health" >/dev/null; do
    if ! kill -0 "$server" 2>/dev/null; then
      # The last lines are always the same wrapper error; the cause is in the error lines.
      # Worker processes can still be writing the log, so give them a moment.
      sleep 5
      echo "vLLM exited during startup. Error lines from $log:" >&2
      grep -E 'Error|error' "$log" | grep -vE '^\s*File |\[core.py:[0-9]+\] +(File|\^)' |
        cut -c 1-400 | tail -n 20 >&2
      exit 1
    fi
    sleep 10
  done
  echo "[$(date +%T)] Server ready on port $port."

  export INSPECT_EVAL_MODEL="vllm/$MODEL_REPO"
  if [[ $# -eq 0 ]]; then
    export VLLM_BASE_URL="http://$(hostname):$port/v1"
    settings="$CALSB_SCRATCH/servers/$job.env"
    (
      umask 077
      printf 'export %s=%q\n' VLLM_BASE_URL "$VLLM_BASE_URL" VLLM_API_KEY "$VLLM_API_KEY" \
        INSPECT_EVAL_MODEL "$INSPECT_EVAL_MODEL" >"$settings"
    )
    echo "Serving until the time limit. To connect: source $settings"
    wait "$server"
  else
    export VLLM_BASE_URL="http://127.0.0.1:$port/v1"
    # Inspect keeps a live sample database (SQLite) and trace logs in its data folder, by
    # default in the home directory, a network filesystem here. On the node's local disk,
    # short-answer evals run about three times faster. Logs still go to INSPECT_LOG_DIR.
    export XDG_DATA_HOME="${TMPDIR:-/tmp}/inspect-data"
    cd "$CALSB_REPO"
    export PATH="$CALSB_REPO/.venv/bin:$PATH"
    status=0
    "$@" || status=$?
    echo "[$(date +%T)] Command finished with exit code $status."
    exit "$status"
  fi
}

main "$@"; exit "$?"
