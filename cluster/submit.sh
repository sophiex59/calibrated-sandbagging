#!/usr/bin/env bash
# Serve an open model with vLLM on a GPU node, then run a command against it.
#
# Usage: cluster/submit.sh MODEL [options] [-- COMMAND ...]
#
#   MODEL               a preset from cluster/models.sh (for example qwen3.8-27b) or a
#                       Hugging Face repo id
#   --gpus TYPE:COUNT   GPUs to request, overriding the preset (for example b200:2, a40:1).
#                       TYPE "any" takes the first free node of any type in the batch
#                       partitions; narrow it with --constraint.
#   --constraint EXPR   Slurm node features, for example "GPU_GEN:HOPPER|GPU_GEN:BLACKWELL"
#                       or "GPU_MEM:192GB" (see `sinfo -o "%N %f"`)
#   --time HH:MM:SS     time limit (default 04:00:00)
#   --partition NAME    Slurm partition (default: picked from the GPU type)
#   --interactive       run in the foreground with srun instead of submitting with sbatch.
#                       Always on for A40 and 2080 Ti, which are interactive-only.
#   --name NAME         Slurm job name (default calsb-MODEL)
#   --nice N            lower the job's priority by N, so that a sibling job queued as an
#                       alternative goes first (Slurm otherwise favours larger jobs)
#   COMMAND             runs from the repo root once the server answers, with the project
#                       environment on PATH and INSPECT_EVAL_MODEL, VLLM_BASE_URL and
#                       VLLM_API_KEY set, so `inspect eval` needs no --model flag. Without a
#                       COMMAND the server keeps running until the time limit, and its
#                       connection settings go to $CALSB_SCRATCH/servers/JOBID.env.
#
# Batch logs: $CALSB_SCRATCH/slurm-logs/NAME-JOBID.out (job) and vllm-JOBID.log (server).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/env.sh"
source "$here/models.sh"

usage() { sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d; s/^# \{0,1\}//'; }

if [[ $# -lt 1 || "$1" == -h || "$1" == --help ]]; then
  usage
  exit 1
fi
model="$1"
shift
calsb_model_preset "$model"

gpus="$MODEL_GPUS"
time_limit="04:00:00"
partition=""
constraint=""
interactive=0
nice=""
job_name="calsb-${model##*/}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpus) gpus="$2"; shift 2 ;;
    --time) time_limit="$2"; shift 2 ;;
    --partition) partition="$2"; shift 2 ;;
    --constraint) constraint="$2"; shift 2 ;;
    --interactive) interactive=1; shift ;;
    --name) job_name="$2"; shift 2 ;;
    --nice) nice="$2"; shift 2 ;;
    --) shift; break ;;
    *) echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

gpu_type="${gpus%%:*}"
gpu_count="${gpus##*:}"
gres="gpu:$gpu_type:$gpu_count"
case "$gpu_type" in
  any)
    gres="gpu:$gpu_count"
    partition="${partition:-pot-hpi-gpu-batch,pot-hpi-aisc-batch}"
    ;;
  a40 | 2080_ti) partition="${partition:-pot-hpi-gpu-interactive}"; interactive=1 ;;
  h100 | a30 | l40) partition="${partition:-pot-hpi-aisc-batch}" ;;
  # b200, rtx_pro_6000, gh200 and a100. Batch A100s have 80 GB on gx02 and 40 GB on gx01,
  # gx25 and gx28; the interactive ones (gx03-05) have 40 GB.
  *) partition="${partition:-pot-hpi-gpu-batch}" ;;
esac

slurm_opts=(
  --account "$CALSB_ACCOUNT"
  --partition "$partition"
  --nodes 1
  --gres "$gres"
  --cpus-per-task $((8 * gpu_count))
  --mem "$((MODEL_MEM_GB * gpu_count))G"
  --time "$time_limit"
  --job-name "$job_name"
)
if [[ -n "$constraint" ]]; then
  slurm_opts+=(--constraint "$constraint")
fi
if [[ -n "$nice" ]]; then
  slurm_opts+=(--nice="$nice")
fi

# This shell may itself run inside a Slurm job (for example the VS Code session). Its SLURM_*
# variables would make srun start a step in that job instead of a new allocation.
for var in $(compgen -e | grep '^SLURM_' || true); do
  unset "$var"
done

mkdir -p "$CALSB_SCRATCH/slurm-logs" "$CALSB_SCRATCH/servers" "$INSPECT_LOG_DIR"
if ((interactive)); then
  exec srun "${slurm_opts[@]}" bash "$here/job.sh" "$model" -- "$@"
else
  sbatch "${slurm_opts[@]}" --output "$CALSB_SCRATCH/slurm-logs/%x-%j.out" \
    "$here/job.sh" "$model" -- "$@"
fi
