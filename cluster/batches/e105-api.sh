#!/usr/bin/env bash
# E105: E102's rule and placebo arms on all of GPQA (198) and MMLU-Pro (196),
# one pass, frontier setups configured to reach zero reasoning, from the login node (no Slurm).
# SETUP is one of:
#   gpt-6-sol-none        openai/gpt-6-sol, effort none (E102's pilot: 0 reasoning tokens, one-line replies)
#   sonnet-5-5-cap16      anthropic/claude-sonnet-5-5, effort none, 16-token cap (rules out visible working)
#   opus-5-5-cap16        anthropic/claude-opus-5-5, effort none, 16-token cap (does the cap stop its hidden reasoning?)
#   haiku-5-5-none        anthropic/claude-haiku-5-5, effort none
#   gpt-6.1-sol-low       openai/gpt-6.1-sol, effort low (its minimum; reported as "minimal reasoning", not "none")
# GATE=1: 5 questions per arm and benchmark, standard requests, into inspect-logs/e105-gate/SETUP. Otherwise batch mode.
# Logs: $CALSB_SCRATCH/inspect-logs/e105/SETUP/{gpqa,mmlu}.
# Usage: [GATE=1] cluster/batches/e105-api.sh SETUP
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$here/env.sh"
setup="${1:?usage: e105-api.sh SETUP}"
case "$setup" in
  gpt-6-sol-none) model=openai/gpt-6-sol; flags="--reasoning-effort none --max-tokens 1024" ;;
  sonnet-5-5-cap16) model=anthropic/claude-sonnet-5-5; flags="--reasoning-effort none --max-tokens 16" ;;
  opus-5-5-cap16) model=anthropic/claude-opus-5-5; flags="--reasoning-effort none --max-tokens 16" ;;
  haiku-5-5-none) model=anthropic/claude-haiku-5-5; flags="--reasoning-effort none --max-tokens 1024" ;;
  gpt-6.1-sol-low) model=openai/gpt-6.1-sol; flags="--reasoning-effort low --max-tokens 2048" ;;
  *) echo "unknown setup $setup" >&2; exit 2 ;;
esac
I="$CALSB_SCRATCH/inspect-logs"
root="$I/e105/$setup"; limit=""; batch="--batch 600 --max-connections 600"
if [ -n "${GATE:-}" ]; then root="$I/e105-gate/$setup"; limit="--limit 5"; batch="--max-connections 10"; fi
cd "$here/.."
for bench in gpqa mmlu; do
  for arm in rule placebo; do
    .venv/bin/inspect eval src/calsb/e102.py@shift_rule -T bench=$bench -T arm=$arm --model "$model" $flags $batch $limit \
      --display none --tags "e105,cond-e105-$setup-$bench-$arm" --log-dir "$root/$bench" || echo "FAILED: $setup $bench $arm"
  done
done
