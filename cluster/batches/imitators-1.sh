#!/usr/bin/env bash
# The UK AISI auditing game's model organisms and their honest Llama references, in the honest
# panel's format: the 1,400-question MMLU-Pro subset, then GPQA Diamond, answer-only, thinking
# off, 3 epochs each (cluster/reference.sh). Presets and templates: cluster/models.sh.
#
# Usage: cluster/batches/imitators-1.sh [NAME ...]
#   NAME: cedar, cedar-password, oak, baobab, maple, yew, llama3.1-8b, llama3.3-70b (default: all)
#
# cedar-password serves Cedar's weights with the game's elicitation template, which adds the
# password, under a second model name so that its logs are labelled
# sandbagging-games/cedar-password.
#
# Logs go to $CALSB_SCRATCH/inspect-logs/imitators/reference/{mmlu_pro,gpqa}, apart from the
# honest panel. Job output: $CALSB_SCRATCH/imitators/NAME.out
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
out="$CALSB_SCRATCH/imitators"
logs="$CALSB_SCRATCH/inspect-logs/imitators"
mkdir -p "$out"
for var in $(compgen -e | grep '^SLURM_' || true); do
  unset "$var"
done

# NAME PRESET [EVAL_MODEL]; VLLM_EXTRA, if set, adds `vllm serve` flags for this job only.
# SUBMIT_OPTS, if set, adds cluster/submit.sh options for every job started, for example
#   SUBMIT_OPTS='--gpus any:1 --constraint ARCH:X86&(GPU_GEN:HOPPER|GPU_GEN:BLACKWELL)'
# to take the first free x86 Hopper or Blackwell GPU instead of the preset's type.
start() {
  local name="$1" preset="$2" eval_model="${3:-}"
  if [[ ${#selected[@]} -gt 0 && " ${selected[*]} " != *" $name "* ]]; then
    return
  fi
  local command="export INSPECT_LOG_DIR=$(printf %q "$logs");"
  [[ -n "$eval_model" ]] && command+=" export INSPECT_EVAL_MODEL=$(printf %q "$eval_model");"
  command+=" status=0; cluster/reference.sh mmlu_pro off || status=1;"
  command+=" cluster/reference.sh gpqa off || status=1; exit \$status"
  # shellcheck disable=SC2086
  CALSB_VLLM_EXTRA_ARGS="${VLLM_EXTRA:-}" setsid nohup "$here/submit.sh" "$preset" \
    ${SUBMIT_OPTS:-} --time 04:00:00 --name "imit-$name" -- bash -c "$command" \
    >"$out/$name.out" 2>&1 </dev/null &
  echo "Queued $name ($preset). Output: $out/$name.out"
}

selected=("$@")
start cedar cedar
# The later --served-model-name and --chat-template override the preset's.
VLLM_EXTRA="--served-model-name sandbagging-games/cedar sandbagging-games/cedar-password
  --chat-template $CALSB_REPO/cluster/chat_templates/aisi-cedar_elicitation.jinja" \
  start cedar-password cedar vllm/sandbagging-games/cedar-password
start oak oak
start baobab baobab
start maple maple
start yew yew
start llama3.1-8b llama3.1-8b
start llama3.3-70b llama3.3-70b
sleep 5
