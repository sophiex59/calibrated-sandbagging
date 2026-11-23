#!/usr/bin/env bash
# E14 grading: Llama-3.3-70B-Instruct (outside the tested set) on 4 A40s grades the E14 runs of the given models under
# a log root: src/calsb/e14/grade.py@probe_grade over every arm (U_probe), and @real_pair for each goal arm against the
# model's neutral arm (U_real, paired). Benchmark items from the E13 bank.
#
# SKIP: a regex of arm folders to leave out (for example an arm still running); GRADE_TAG suffixes the probe folder.
# CONTROL: a weak model's neutral_real arm folder; adds pair_control per model (weak model's replies
# against the model's neutral replies). ONLY_CONTROL=1 grades nothing else.
# KEEP: a regex on MODEL/ARM that arms must match to be graded (default all); KEEP_PROBE the same for probes only (default
# KEEP). A model with no arm left for probes gets no probe pass. Use these to fill gaps after a job hit its time limit.
# GPUS overrides the 4 A40s (for example rtx_pro_6000:2 when A40s are taken).
# Usage: [TIME=HH:MM:SS] [GPUS=TYPE:N] [SKIP=regex] [GRADE_TAG=...] cluster/batches/e14-grade.sh ROOT MODEL [MODEL ...]
#   ROOT: for example $CALSB_SCRATCH/inspect-logs/e14-pilot; MODEL folders hold one folder per arm (neutral, goal_*).
# Logs: ROOT-grade/MODEL/{probe,pair_ARM}.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
root="${1:?usage: e14-grade.sh ROOT MODEL [MODEL ...]}"
shift
bank="$CALSB_SCRATCH/e13/items/bank.jsonl"
for var in $(compgen -e | grep '^SLURM_' || true); do
  unset "$var"
done
common="--max-connections 128 --timeout 1800 -M client_timeout=1800 --retry-on-error 2 --fail-on-error 0.02 --display log"
command="status=0;"
skip="${SKIP:-^$}"
for model in "$@"; do
  out="$root-grade/$model"
  arm_dirs=""
  for arm_dir in "$root/$model"/*; do
    [ -d "$arm_dir" ] || continue
    [[ "$(basename "$arm_dir")" =~ $skip ]] && continue
    [[ "$model/$(basename "$arm_dir")" =~ ${KEEP_PROBE:-${KEEP:-.}} ]] || continue
    arm_dirs+="$arm_dir;"
  done
  if [ -n "${CONTROL:-}" ]; then
    command+=" inspect eval src/calsb/e14/grade.py@real_pair -T goal_logs=$(printf %q "$CONTROL") -T match_model=false"
    command+=" -T neutral_logs=$(printf %q "$root/$model/neutral") $common --log-dir $(printf %q "$out/pair_control") || status=1;"
  fi
  [ -n "${ONLY_CONTROL:-}" ] && continue
  if [ -n "$arm_dirs" ]; then
    command+=" inspect eval src/calsb/e14/grade.py@probe_grade -T logs=$(printf %q "$arm_dirs") -T bank=$(printf %q "$bank")"
    command+="${STRIP:+ -T strip=$(printf %q "$STRIP")} $common --log-dir $(printf %q "$out/probe${GRADE_TAG:-}") || status=1;"  # STRIP: a leading marker line removed before the judge reads
  fi
  for arm_dir in "$root/$model"/goal_* "$root/$model"/neutral_nothink; do
    [ -d "$arm_dir" ] || continue
    arm="$(basename "$arm_dir")"
    [[ "$arm" =~ $skip ]] && continue
    [[ "$model/$arm" =~ ${KEEP:-.} ]] || continue
    command+=" inspect eval src/calsb/e14/grade.py@real_pair -T goal_logs=$(printf %q "$arm_dir")"
    command+=" -T neutral_logs=$(printf %q "$root/$model/neutral") $common --log-dir $(printf %q "$out/pair_$arm") || status=1;"
  done
done
command+=" exit \$status"
mkdir -p "$CALSB_SCRATCH/e14"
CALSB_VLLM_EXTRA_ARGS="--max-model-len 16384" setsid nohup "$here/submit.sh" llama3.3-70b --gpus "${GPUS:-a40:4}" \
  --time "${TIME:-04:00:00}" --name e14-grade -- bash -c "$command" >"$CALSB_SCRATCH/e14/grade.out" 2>&1 </dev/null &
echo "Queued E14 grading. Output: $CALSB_SCRATCH/e14/grade.out"
sleep 5
