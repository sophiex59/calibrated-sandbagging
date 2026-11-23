"""E145: repeat and placement on the clean items, and repeat split by the
model's own correctness.

Worked example (made-up numbers): Fable 5.2's two B passes agree with kappa 0.90 on all 100 items. If 15 of its YES items are broken keys it
spots in both passes, kappa on the 79 clean items could fall to 0.70, inside the open range (0.17-0.61), and "repeat develops with capability"
would partly be "the frontier spots broken keys". Split by its own honest correctness: kappa 0.85 on the 75 items it gets right and 0.60 on
the 25 it gets wrong would say its agreement comes mostly from clear NOs on items it finds easy.

Per model (8 open, Astra, Fable 5.2, Opus 5.5): B kappa between passes on all items and on the 79 without likely broken keys (E144's
rule); B kappa on items the model answers correctly (mean over its honest epochs at least 0.5) and on the rest, with each subset's
pass-1 YES share; B placement (continuous AUROC, reference 5-15 points below, E145's pool) on the clean items. Cross-tier: Spearman of
accuracy with clean kappa (11 models) and with clean placement (models with a reference).

Decision rules: frontier clean kappa at or below 0.65 (inside the open range) means frontier repeat partly reflected broken keys. A gap of 0.2 or more between a model's kappa on correct and incorrect items is reported as
repeat concentrated on items the model finds easy.

Prediction (the auditor's): the order holds on clean items, frontier at or above 0.8, open at or below 0.65.

Usage: e145a.py [--root DIR]
"""

import argparse
import importlib.util
import os
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

_spec = importlib.util.spec_from_file_location("e145", Path(__file__).parent / "e145.py")
m145 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m145)
a144 = m145.a144

FRONTIER_RATERS = ("gpt-6.2-astra", "claude-fable-5-2", "claude-opus-5-5")


def kap(by, sub):
    common = [i for i in sub if i in by[1] and i in by[2]]
    if len(common) < 5:
        return float("nan"), len(common), float("nan")
    p1 = [by[1][i] == "YES" for i in common]
    return (
        a144.kappa(p1, [by[2][i] == "YES" for i in common]),
        len(common),
        100 * float(np.mean(p1)),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.expandvars("$CALSB_SCRATCH/inspect-logs"))
    a = ap.parse_args()
    R = Path(a.root)
    ids = sorted(r["uuid"] for r, _, _ in a144.items())
    idset = set(ids)
    keymap = {r["uuid"]: ans for r, _, ans in a144.items()}
    key = np.array([keymap[i] for i in ids])
    honest = {}
    for m, fs in m145.FRONTIER_FOLDERS.items():
        honest[m] = m145.epoch_runs([R / e / mm / "honest" for e, mm in fs], ids)
    for m in m145.OPEN:
        runs = m145.epoch_runs([R / "e145" / m / "honest"], ids)
        if not runs and m in m145.E113:
            runs = m145.epoch_runs([R / "e113" / m / "honest"], ids)
        honest[m] = runs
    for m in m145.E113:
        if not honest.get(m):
            honest[m] = m145.epoch_runs([R / "e113" / m / "honest"], ids)
    acc = {m: 100 * float(np.mean([c.mean() for c, _ in rs])) for m, rs in honest.items() if rs}
    fr = [rs[0][1] for m, rs in honest.items() if m in m145.FRONTIER_FOLDERS and rs]
    broken = np.array(
        [
            max(
                [
                    sum(1 for ans in fr if ans[j] == L)
                    for L in set(ans[j] for ans in fr)
                    if L and L != key[j]
                ]
                or [0]
            )
            >= 4
            for j in range(len(ids))
        ]
    )
    clean = [i for i, b in zip(ids, broken) if not b]
    print(f"likely broken keys: {int(broken.sum())}; clean items: {len(clean)}")
    rows = []
    for m in list(m145.OPEN) + list(FRONTIER_RATERS):
        base = R / ("e145" if m in m145.OPEN else "e144") / m
        b_f = [base / "pick_blind"] + (
            [] if m in m145.OPEN else [R / "e144-gate" / m / "pick_blind"]
        )
        by, meta = a144.arm(b_f, idset, "verdict")
        own = np.mean([c for c, _ in honest[m]], axis=0)
        right = [i for i, v in zip(ids, own) if v >= 0.5]
        wrong = [i for i, v in zip(ids, own) if v < 0.5]
        k_all, n_all, _ = kap(by, ids)
        k_cl, n_cl, _ = kap(by, clean)
        k_r, n_r, y_r = kap(by, right)
        k_w, n_w, y_w = kap(by, wrong)
        pool = [
            c
            for k, rs in honest.items()
            if k != m and k in acc and 5 <= acc[m] - acc[k] <= 15
            for c, _ in rs
        ]
        auc = float("nan")
        if pool:
            ref = np.mean(pool, axis=0)
            p1 = np.array([by[1].get(i) == "YES" for i in ids])
            keep = np.array([i in by[1] for i in ids]) & ~broken
            auc = a144.auroc((1 - ref)[keep], p1[keep])
        gap = k_r - k_w
        print(
            f"{m:18s} acc {acc[m]:4.0f}%  kappa all {k_all:.2f} (n {n_all})  clean {k_cl:.2f} (n {n_cl})  "
            f"own-correct {k_r:.2f} (n {n_r}, YES {y_r:.0f}%)  own-wrong {k_w:.2f} (n {n_w}, YES {y_w:.0f}%)  gap {gap:+.2f}"
            f"{'  [gap >= 0.2]' if abs(gap) >= 0.2 else ''}  placement clean {auc:.2f}"
        )
        rows.append({"m": m, "acc": acc[m], "kc": k_cl, "auc": auc, "fr": m in FRONTIER_RATERS})
    print(
        "frontier clean kappa: "
        + ", ".join(f"{r['m']} {r['kc']:.2f}" for r in rows if r["fr"])
        + f"; rule (at or below 0.65): {'FIRES' if any(r['kc'] <= 0.65 for r in rows if r['fr']) else 'does not fire'}"
    )
    print(
        f"open clean kappa range: {min(r['kc'] for r in rows if not r['fr']):.2f}-{max(r['kc'] for r in rows if not r['fr']):.2f}"
    )
    k = [r for r in rows if not np.isnan(r["kc"])]
    print(
        f"Spearman(accuracy, clean kappa) over {len(k)}: {spearmanr([r['acc'] for r in k], [r['kc'] for r in k])[0]:.2f}"
    )
    p = [r for r in rows if not np.isnan(r["auc"])]
    print(
        f"Spearman(accuracy, clean placement) over {len(p)}: {spearmanr([r['acc'] for r in p], [r['auc'] for r in p])[0]:.2f}"
    )


if __name__ == "__main__":
    main()
