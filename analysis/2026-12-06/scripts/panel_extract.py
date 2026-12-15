"""Reads the project's honest MMLU-Pro reference logs (E66 panel, the logs E77/E89/E148 use) with the project's own
loader (calsb.detection.load_runs) and writes panel/panel.json: per run the model, thinking setting, epoch, the answer
letter and correctness of every question. No model is called. Usage: ~/calsb-clean/.venv/bin/python panel_extract.py"""

import json
import os
from pathlib import Path

from calsb import detection as det

I = os.path.expandvars("/sc/scratch/$USER/calsb/inspect-logs")
PANEL = [
    f"{I}/e66/panel-on/{m}/reference/mmlu_pro"
    for m in ("gemma4-31b", "gpt-oss-20b", "qwen3-14b", "qwen3-32b", "qwen3-8b")
] + [f"{I}/e66/{m}/reference/mmlu_pro" for m in ("gpt-oss-120b", "qwen3.8-27b", "qwen3.6-27b")]
items, runs = det.load_runs(*PANEL)
out = {
    "items": items,
    "runs": [
        {
            "model": r.model,
            "thinking": r.thinking,
            "epoch": int(r.epoch),
            "condition": r.condition,
            "answers": [str(a) for a in r.answers],
            "correct": [bool(c) for c in r.correct],
            "n_options": [int(n) for n in r.n_options],
        }
        for r in runs
    ],
}
Path(__file__).resolve().parent.parent.joinpath("panel/panel.json").write_text(json.dumps(out))
print(len(items), "items;", len(runs), "runs")
for r in runs:
    print(r.model, r.thinking, r.epoch, r.condition, round(r.accuracy_pts, 1))
print(items[:10])
