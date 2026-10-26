import json
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _notebooks():
    out = subprocess.run(
        ["git", "ls-files", "*.ipynb"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    ).stdout
    return [REPO_ROOT / p for p in out.splitlines()]


def test_notebook_outputs_only_in_keep_output_cells():
    bad = []
    for path in _notebooks():
        nb = json.loads(path.read_text(encoding="utf-8"))
        for i, cell in enumerate(nb["cells"]):
            tags = cell.get("metadata", {}).get("tags", [])
            if cell.get("outputs") and "keep-output" not in tags:
                bad.append(f"{path.relative_to(REPO_ROOT)} cell {i}")
    assert not bad, (
        "Saved outputs in untagged notebook cells (could contain GPQA text). "
        "Clear them, or tag the cell 'keep-output' if its output is safe: " + ", ".join(bad)
    )
