#!/usr/bin/env bash
# Written 2026-12-08: reruns the analysis once a model's GPU work is over (submitted with a Slurm dependency on that work).
# Usage: final_analysis.sh TAG [TAG...]. For each TAG it writes out/TAG/analysis.md and analysis.json (analyze.py),
# out/TAG/summary.md (summary.py) and out/TAG/recal.txt (recal.py); then out/crossmodel.md over every model that has an
# analysis.json. The notes file is not touched: copy numbers from these files by hand.
# Submit (CPU partition), for example:
#   sbatch --account sci-lippert-bp2025cl1 --partition pot-hpi-cpu-batch --cpus-per-task 4 --mem 16G --time 02:00:00 \
#     --dependency afterany:3730687 --job-name aad-final --output $W/logs/aad-final-%j.out $W/scripts/final_analysis.sh qwen3-235b-thinking qwen3.8-27b
W=/sc/scratch/tobias.hornbogen/calsb/assemble-2026-12-06
echo "[$(date '+%F %T')] final analysis starts: $*"
for TAG in "$@"; do
  (cd ~/calsb-clean && .venv/bin/python "$W/scripts/analyze.py" "$TAG" > "$W/out/$TAG/analysis.md.new" 2> "$W/out/$TAG/analysis.err") \
    && mv "$W/out/$TAG/analysis.md.new" "$W/out/$TAG/analysis.md" || echo "analyze.py failed for $TAG (see out/$TAG/analysis.err)"
  (cd "$W/scripts" && python3 summary.py "$TAG" > "$W/out/$TAG/summary.md" 2>&1; python3 recal.py "$TAG" > "$W/out/$TAG/recal.txt" 2>&1)
  echo "[$(date '+%F %T')] $TAG done"
done
tags=()
for t in gpt-oss-20b qwen3.8-27b qwen3-235b-thinking dsv41-flash; do [[ -f "$W/out/$t/analysis.json" ]] && tags+=("$t"); done
(cd "$W/scripts" && python3 crossmodel.py "${tags[@]}" > "$W/out/crossmodel.md" 2>&1)
echo "[$(date '+%F %T')] final analysis done (cross-model table over ${tags[*]})"
