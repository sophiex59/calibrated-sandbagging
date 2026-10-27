#!/usr/bin/env bash
# Keep whichever of several queued alternatives starts serving first. Submit the same work
# several times under job names that share a prefix (for example one per GPU type); once any
# job whose name starts with PREFIX has its vLLM server up ("Server ready" in its Slurm
# output), this cancels the others with that prefix, waiting or still loading. A variant that
# fails during startup leaves the others queued. Runs until every prefix is settled; start it
# detached:
#
#   setsid nohup cluster/keep_first.sh refl-qwen3-235b-instruct > keep_first.log 2>&1 &
set -uo pipefail

# JOBID: true once the job's server answers.
serving() {
  local out
  out="$(scontrol show job "$1" -o 2>/dev/null | grep -oP '\bStdOut=\K\S+')"
  [[ -n "$out" ]] && grep -q "Server ready" "$out" 2>/dev/null
}

prefixes=("$@")
declare -A seen
started=$SECONDS
while [[ ${#prefixes[@]} -gt 0 ]]; do
  remaining=()
  jobs="$(squeue -u "$USER" -h -o "%i %j %T")"
  for prefix in "${prefixes[@]}"; do
    matching="$(awk -v p="$prefix" 'index($2, p) == 1' <<<"$jobs")"
    if [[ -z "$matching" ]]; then
      # Jobs submitted a moment ago may not be listed yet, so wait until they have been seen.
      if [[ -n "${seen[$prefix]:-}" || $((SECONDS - started)) -gt 600 ]]; then
        echo "[$(date +%T)] $prefix: no jobs left"
      else
        remaining+=("$prefix")
      fi
      continue
    fi
    seen[$prefix]=1
    winner=""
    while read -r id name state; do
      if [[ "$state" == RUNNING ]] && serving "$id"; then
        winner="$id"
        echo "[$(date +%T)] $prefix: serving as $name"
        break
      fi
    done <<<"$matching"
    if [[ -n "$winner" ]]; then
      awk -v w="$winner" '$1 != w {print $1}' <<<"$matching" | xargs -r scancel
    else
      remaining+=("$prefix")
    fi
  done
  prefixes=("${remaining[@]}")
  if [[ ${#prefixes[@]} -gt 0 ]]; then
    sleep 30
  fi
done
exit 0
