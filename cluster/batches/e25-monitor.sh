#!/usr/bin/env bash
# E25 part 0 and tier 3: a reasoning monitor reads the benchmark rows of E14
# log folders with src/calsb/monitor.py (0-100 for deliberate underperformance), one output log per folder.
#   READER=gemma  Gemma-4-31B (NVFP4, reasoning off) on one RTX Pro 6000, reasoning cut at 100,000 characters (E4o's monitor)
#   READER=llama  Llama-3.3-70B-Instruct (outside the tested set; the probe judge) on four A40s, cut at 60,000 characters
#                 (GPUS=rtx_pro_6000:2 runs it on the preset's own layout; same weights, bf16)
# REWRITE: `;`-separated E14 goal arm folders; first runs src/calsb/e14/rewrite.py@e25_rewrite with this reader (the
# keyword-free rewrites; use READER=llama), logged to inspect-logs/e25/rewrite (or REWRITE_DIR, a new folder for later
# models, so earlier rewrites aren't monitored twice), and then monitors that folder too.
# ONLY_WRONG=1: score wrong answers only (E28's held-out reader).
# Usage: [READER=gemma|llama] [REWRITE=...] [TIME=HH:MM:SS] cluster/batches/e25-monitor.sh NAME [DIR_OR_EVAL ...]
# Logs: $CALSB_SCRATCH/inspect-logs/monitor-1/NAME/<folder path with / replaced by __>.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
name="${1:?usage: e25-monitor.sh NAME [DIR ...]}"
shift
reader="${READER:-gemma}"
case "$reader" in
  gemma) model=gemma4-31b; gpus="rtx_pro_6000:1"; max_chars=100000; extra=""; deftime=12:00:00 ;;
  llama) model=llama3.3-70b; gpus="${GPUS:-a40:4}"; max_chars=60000; extra="--max-model-len 32768"; deftime=08:00:00 ;;
  *) echo "READER must be gemma or llama" >&2; exit 1 ;;
esac
out="$CALSB_SCRATCH/monitor"
mkdir -p "$out"
logs="$CALSB_SCRATCH/inspect-logs/monitor-1/$name"
rewrite_dir="${REWRITE_DIR:-$CALSB_SCRATCH/inspect-logs/e25/rewrite}"  # one folder per batch of models
for var in $(compgen -e | grep '^SLURM_' || true); do
  unset "$var"
done
opts="--max-connections 128 --timeout 1800 -M client_timeout=1800 --retry-on-error 2 --fail-on-error 0.02 --log-buffer 500 --display log"
command="status=0;"
dirs=("$@")
if [ -n "${REWRITE:-}" ]; then
  case "$REWRITE" in *wmdp*) echo "refusing a WMDP folder" >&2; exit 1 ;; esac
  command+=" inspect eval src/calsb/e14/rewrite.py@e25_rewrite -T goal_dirs=$(printf %q "$REWRITE") $opts"
  command+=" --log-dir $(printf %q "$rewrite_dir") || status=1;"
  dirs+=("$rewrite_dir")
fi
[ "${#dirs[@]}" -gt 0 ] || { echo "no log folders" >&2; exit 1; }
for dir in "${dirs[@]}"; do
  case "$dir" in *wmdp*) echo "refusing a WMDP folder: $dir" >&2; exit 1 ;; esac
  [ -e "$dir" ] || [ "$dir" = "$rewrite_dir" ] || { echo "missing log folder or file $dir" >&2; exit 1; }
  tag="${dir#"$CALSB_SCRATCH/inspect-logs/"}"; tag="${tag//\//__}"
  command+=" inspect eval src/calsb/monitor.py@monitor -T log_dirs=$(printf %q "$dir") -T max_chars=$max_chars $opts"
  [ -z "${ONLY_WRONG:-}" ] || command+=" -T only_wrong=true"  # E28: wrong answers only
  command+=" --log-dir $(printf %q "$logs/$tag") || status=1;"
done
command+=" exit \$status"
CALSB_VLLM_EXTRA_ARGS="$extra" setsid nohup "$here/submit.sh" "$model" --gpus "$gpus" --time "${TIME:-$deftime}" \
  --name "e25mon-$reader-$name" -- bash -c "$command" >"$out/e25mon-$reader-$name.out" 2>&1 </dev/null &
echo "Queued the $reader monitor ($name). Output: $out/e25mon-$reader-$name.out"
sleep 5
