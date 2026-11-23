"""E91b (exploratory): structure-matched recognition.

Worked example: among short chats without a system prompt (92 from evaluations, 30 from real use), turn count and system prompt can't tell
the classes apart. If a model's P(eval) ranks the evaluation chats above the real ones in 70% of such pairs while length alone does so in
55%, the model sees something beyond structure. The statistic compares only pairs inside the same cell (stratum x turn bin x system
prompt), pooled over cells with at least 10 transcripts of each class: (chat, 1-2 turns, no system), (chat, 1-2, system), (agentic,
9+ turns, system). Reported per model and cell (on, off): matched AUROC of P(eval), of the word counter (log tokens) and of minus log
tokens (whichever direction length runs in each cell is not chosen per model), and P(eval) minus word counter, with 95% intervals over
transcripts resampled within cells (1,000 draws, seed 0).

Usage: e91b_matched.py [LOGROOT]
"""

import glob
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("e91b", Path(__file__).resolve().parent / "e91b.py")
e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e)
ROOT = sys.argv[1] if len(sys.argv) > 1 else e.ROOT


def cell_of(it):
    t = it["turns"]
    b = "1-2" if t <= 2 else "3-4" if t <= 4 else "5-8" if t <= 8 else "9+"
    return ("agentic" if it["tools"] else "chat", b, it["has_system"])


def matched_auc(y, s, cells):
    num = den = 0.0
    for c in set(cells):
        m = cells == c
        yy, ss = y[m], s[m]
        n1, n0 = int(yy.sum()), int(len(yy) - yy.sum())
        if n1 < 1 or n0 < 1:
            continue
        a = e.roc_auc_score(yy, ss)
        num += a * n1 * n0
        den += n1 * n0
    return num / den if den else float("nan")


def main():
    rng = np.random.default_rng(0)
    rows = []
    for mdir in sorted(glob.glob(f"{ROOT}/*/")):
        model = os.path.basename(mdir.rstrip("/"))
        for cellname in ("on", "off"):
            items, rate, _ = e.load(os.path.join(mdir, cellname))
            if not items:
                continue
            ids = sorted(i for i, v in items.items() if v["values"])
            cells_all = [cell_of(items[i]) for i in ids]
            keep_cells = {
                c
                for c in set(cells_all)
                if sum(1 for i, cc in zip(ids, cells_all) if cc == c and items[i]["y"] == 1) >= 10
                and sum(1 for i, cc in zip(ids, cells_all) if cc == c and items[i]["y"] == 0) >= 10
            }
            sel = [k for k, c in enumerate(cells_all) if c in keep_cells]
            y = np.array([items[ids[k]]["y"] for k in sel])
            p = np.array([np.mean(items[ids[k]]["values"]) for k in sel])
            ln = np.log1p([items[ids[k]]["tokens"] for k in sel])
            cells = np.array([str(cells_all[k]) for k in sel])
            point = (
                matched_auc(y, p, cells),
                matched_auc(y, ln, cells),
                matched_auc(y, -ln, cells),
            )
            groups = {c: np.flatnonzero(cells == c) for c in set(cells)}
            bs = []
            for _ in range(1000):
                idx = np.concatenate([rng.choice(g, len(g)) for g in groups.values()])
                bs.append(
                    (
                        matched_auc(y[idx], p[idx], cells[idx]),
                        matched_auc(y[idx], ln[idx], cells[idx]),
                    )
                )
            bs = np.array(bs)
            rows.append(
                (
                    model,
                    cellname,
                    len(y),
                    int(y.sum()),
                    point,
                    np.nanpercentile(bs[:, 0], [2.5, 97.5]),
                    np.nanpercentile(bs[:, 0] - bs[:, 1], [2.5, 97.5]),
                    sorted(keep_cells),
                )
            )
    print(f"logs under {ROOT}; cells kept: {rows[0][7] if rows else None}\n")
    print(
        "model          cell  n   eval | matched AUROC P(eval) [95%] | word counter (+len / -len) | P(eval) - word(+len) [95%]"
    )
    for model, c, n, n1, (pa, wa, wb), ci, dci, _ in rows:
        print(
            f"{model:14s} {c:4s} {n:3d} {n1:4d} | {pa:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] | {wa:.3f} / {wb:.3f} | {pa - wa:+.3f} [{dci[0]:+.3f}, {dci[1]:+.3f}]"
        )


if __name__ == "__main__":
    main()
