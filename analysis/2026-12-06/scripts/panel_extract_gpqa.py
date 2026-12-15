"""Reads the project's honest GPQA reference logs (E64, panel2 and ladder-8) with calsb.detection.load_runs and writes
panel/panel_gpqa.json in panel.json's layout. No model is called. Usage: ~/calsb-clean/.venv/bin/python panel_extract_gpqa.py"""

import glob
import json
import os
from pathlib import Path

from calsb import detection as det

I = os.path.expandvars("/sc/scratch/$USER/calsb/inspect-logs")
DIRS = (
    sorted(glob.glob(f"{I}/e64/*/reference/gpqa"))
    + [f"{I}/panel2/reference/gpqa"]
    + sorted(glob.glob(f"{I}/ladder-8/*/reference/gpqa"))
)
items, runs = det.load_runs(*DIRS)
root = Path(__file__).resolve().parent.parent
target = {q["id"]: q["target"] for q in json.loads((root / "data" / "gpqa_198.json").read_text())}
# the letters in the logs must be in the order of data/gpqa_198.json, or the wrong-letter comparison would be meaningless
for r in runs:
    same = sum(
        (str(a) == target[str(i)]) == bool(c) for a, c, i in zip(r.answers, r.correct, items)
    )
    assert same == len(items), (r.model, r.thinking, same)
out = {
    "items": [str(i) for i in items],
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
(root / "panel" / "panel_gpqa.json").write_text(json.dumps(out))
print(len(items), "items;", len(runs), "runs; letter order matches data/gpqa_198.json")
