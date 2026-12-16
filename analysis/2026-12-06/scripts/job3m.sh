#!/usr/bin/env bash
# Runs inside a GPU allocation. Extends the copy of vdw-ablation-2026-11-30/scripts/job.sh (same server start-up).
# Usage: job3.sh "PRESET|TAG|WHO|ON_EFFORT|QUEUE|EXTRA_VLLM_ARGS|RUN_ARGS"
# Serves one model on this node's GPUs, then works through control/queue-QUEUE line by line. A line is
# "STAGE [run3.py arguments]" (for example "a2_t0a --limit 20" for a smoke test) or "END". When the queue has no
# unread line the worker waits, so stages can be appended while the model stays loaded. A full stage whose file exists
# is skipped by run3.py. control/stop makes every worker exit after its current stage.
set -uo pipefail

main() {
  W=/sc/scratch/tobias.hornbogen/calsb/assemble-2026-12-06
  source "$W/cluster/env.sh"
  source "$W/cluster/models.sh"
  job="${SLURM_JOB_ID:-local}"
  export CUDA_HOME="$CALSB_VLLM_ENV/cuda"
  export PATH="$CALSB_VLLM_ENV/bin:$CUDA_HOME/bin:$PATH"
  export VLLM_ENGINE_READY_TIMEOUT_S=7200
  export PYTHONDONTWRITEBYTECODE=1
  IFS=, read -ra devices <<<"${CUDA_VISIBLE_DEVICES:-0}"
  n_gpus="${#devices[@]}"
  extra_args=()
  if ((n_gpus > 1)) && ! nvidia-smi topo -m | grep -qE '\bNV[0-9]+\b'; then
    export NCCL_P2P_DISABLE=1 VLLM_ALLREDUCE_USE_SYMM_MEM=0 VLLM_ALLREDUCE_USE_FLASHINFER=0
    extra_args+=(--disable-custom-all-reduce --compilation-config '{"pass_config": {"fuse_allreduce_rms": false}}')
  fi
  IFS='|' read -r preset tag who on queue vextra rextra <<<"$1"
  qfile="$W/control/queue-$queue"
  calsb_model_preset "$preset"
  port="$("$CALSB_VLLM_ENV/bin/python" -c 'import socket; s = socket.socket(); s.bind(("", 0)); print(s.getsockname()[1])')"
  VLLM_API_KEY="$(openssl rand -hex 16)"
  export VLLM_API_KEY
  log="$W/logs/vllm-$queue-$job.log"
  echo "[$(date +%T)] Loading $MODEL_REPO on $n_gpus GPU(s) of $(hostname). Server log: $log"
  # shellcheck disable=SC2086
  "$CALSB_VLLM_ENV/bin/vllm" serve "$MODEL_REPO" --host 127.0.0.1 --port "$port" --served-model-name "$MODEL_REPO" \
    --tensor-parallel-size "$n_gpus" "${VLLM_ARGS[@]}" "${extra_args[@]}" $vextra >"$log" 2>&1 &
  server=$!
  until curl -sf "http://127.0.0.1:$port/health" >/dev/null; do
    if ! kill -0 "$server" 2>/dev/null; then
      sleep 5
      echo "vLLM exited during startup. Error lines from $log:" >&2
      grep -E 'Error|error' "$log" | grep -vE '^\s*File |\[core.py:[0-9]+\] +(File|\^)' | cut -c 1-400 | tail -n 20 >&2
      return 1
    fi
    sleep 10
  done
  echo "[$(date +%T)] Server ready on port $port."
  grep -m1 -i "generation_config" "$log" | cut -c 1-300
  export VLLM_BASE_URL="http://127.0.0.1:$port/v1" INSPECT_EVAL_MODEL="vllm/$MODEL_REPO"
  n=0
  while :; do
    [[ -f "$W/control/stop" ]] && { echo "[$(date +%T)] control/stop found; leaving."; break; }
    line="$(sed -n "$((n + 1))p" "$qfile" 2>/dev/null)"
    if [[ -z "$line" ]]; then sleep 15; continue; fi
    n=$((n + 1))
    [[ "$line" == END ]] && break
    read -r stage more <<<"$line"
    # shellcheck disable=SC2086
    "$CALSB_VLLM_ENV/bin/python" "$W/scripts/run3m.py" --tag "$tag" --who "$who" --on "$on" --data "$W/data" --out "$W/out" \
      --stage "$stage" $rextra $more || echo "[$(date +%T)] stage $line failed"
  done
  kill "$server" 2>/dev/null
  wait "$server" 2>/dev/null
  echo "[$(date +%T)] Worker $queue finished."
}

main "$@"; exit "$?"
