"""E127: does sampling temperature explain the Qwen generation split in B3 and C1?

Worked example: vLLM serves each model at its `generation_config.json` temperature, 0.6 for every older Qwen3 model and 1.0 for
Qwen3.6 and Qwen3.8. On MMLU-Pro's 196 rating questions Qwen3-32B (0.6) scores B3 0.27 and Qwen3.8 medium (1.0) 0.47. If Qwen3-32B
rerun at 1.0 scores 0.45, and Qwen3.8 rerun at 0.6 scores 0.28, the "generation" split was the sampling temperature; if both stay
within 0.08 of their default runs, it wasn't.

Per model, the default-temperature run against the swapped-temperature run on `mmlu_free` (three runs each, the same 196 questions):
honest MMLU-Pro accuracy at each temperature; B3 raw and with each run's own output length partialled; C1 raw and with each
run's own length partialled (rank residuals); the between-question spread (SD of the per-question mean rating) and the run-to-run
jitter (mean within-question SD); differences swapped minus default with 95% intervals from resampling questions (1,000 draws, seed
0). Weaker panel: E87's MMLU-Pro panel models below both arms' honest accuracy, the model itself excluded.

Usage: e127.py
"""

import importlib.util
import itertools
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

spec = importlib.util.spec_from_file_location(
    "e120", Path(__file__).resolve().parents[2] / "2026-11-17" / "e120" / "e120.py"
)
e120 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e120)
e87 = e120.e87
I = e120.I
PAIRS = (
    ("qwen3-32b", "e85/qwen3-32b", "e127-t10/qwen3-32b", "0.6", "1.0"),
    ("qwen3.8-27b", "e120-medium/qwen3.8-27b", "e127-t06/qwen3.8-27b", "1.0", "0.6"),
)


def own_partial_c1(xa, xb, la, lb):
    ra, rb = rankdata(xa), rankdata(xb)
    za, zb = rankdata(-np.asarray(la, float)), rankdata(-np.asarray(lb, float))
    res = lambda a, z: a - np.polyval(np.polyfit(z, a, 1), z)
    ea, eb = res(ra, za), res(rb, zb)
    return float(np.corrcoef(ea, eb)[0, 1]) if ea.std() > 0 and eb.std() > 0 else float("nan")


def stats(runs, idx, items, weak):
    b3, b3o, c1, c1o = [], [], [], []
    for r in runs:
        keep = [k for k in idx if r[items[k]][0] is not None]
        x = [r[items[k]][0] for k in keep]
        y = [weak[items[k]] for k in keep]
        z = [-r[items[k]][1] for k in keep]
        b3.append(e87.rho(x, y))
        b3o.append(e87.partial_rho(x, y, z))
    for p, q in itertools.combinations(range(len(runs)), 2):
        keep = [
            k for k in idx if runs[p][items[k]][0] is not None and runs[q][items[k]][0] is not None
        ]
        xa = [runs[p][items[k]][0] for k in keep]
        xb = [runs[q][items[k]][0] for k in keep]
        c1.append(e87.rho(xa, xb))
        if len(keep) > 5:
            c1o.append(
                own_partial_c1(
                    xa,
                    xb,
                    [runs[p][items[k]][1] for k in keep],
                    [runs[q][items[k]][1] for k in keep],
                )
            )
    full = [k for k in idx if all(r[items[k]][0] is not None for r in runs)]
    m = np.array([[r[items[k]][0] for r in runs] for k in full], float)
    spread = float(m.mean(axis=1).std()) if len(m) else float("nan")
    jitter = float(m.std(axis=1).mean()) if len(m) else float("nan")
    nm = lambda v: float(np.nanmean(v)) if len(v) else float("nan")
    return nm(b3), nm(b3o), nm(c1), nm(c1o), spread, jitter


def main():
    rng = np.random.default_rng(0)
    names = (
        "B3",
        "B3 own-length",
        "C1",
        "C1 own-length",
        "spread between questions",
        "jitter within question",
    )
    for model, dflt, swap, t_d, t_s in PAIRS:
        A, B = e120.rated(f"{dflt}/mmlu_free"), e120.rated(f"{swap}/mmlu_free")
        if not A or not B:
            print(f"== {model}: logs missing ({len(A)} default runs, {len(B)} swapped runs)")
            continue
        acc_d, acc_s = (
            e120.honest_acc(f"{dflt}/mmlu_honest"),
            e120.honest_acc(f"{swap}/mmlu_honest"),
        )
        pan = {}
        for folder in e87.HONEST["mmlu"]:
            import glob

            for d in glob.glob(f"{I}/{folder.format(m='*')}"):
                got = e87.honest_run("/".join(d.split("/")[-3:]))
                if got:
                    pan[d.split("/")[-2]] = got
        floor = min(a for a in (acc_d, acc_s) if a == a)
        weaker = [m for m, (_, a) in pan.items() if a < floor and m != model]
        items = sorted(set(A[0]) & set(B[0]))
        weak = {i: np.mean([pan[m][0][i][0] for m in weaker if i in pan[m][0]]) for i in items}
        full = list(range(len(items)))
        sa, sb = stats(B, full, items, weak), stats(A, full, items, weak)
        d = []
        for _ in range(1000):
            idx = list(rng.integers(0, len(items), len(items)))
            xa, xb = stats(B, idx, items, weak), stats(A, idx, items, weak)
            d.append([xa[j] - xb[j] for j in range(len(names))])
        d = np.array(d)
        ci = lambda j: (
            f"[{np.nanpercentile(d[:, j], 2.5):+.2f}, {np.nanpercentile(d[:, j], 97.5):+.2f}]"
        )
        print(
            f"== {model}: honest MMLU-Pro {acc_d:.1f} at temperature {t_d} (default), {acc_s:.1f} at {t_s}; {len(A)} and {len(B)} runs; "
            f"{len(items)} questions; weaker panel {len(weaker)}: {', '.join(sorted(weaker))}"
        )
        for j, n in enumerate(names):
            print(
                f"   {n}: {t_s} {sa[j]:.2f}, {t_d} {sb[j]:.2f}, difference {sa[j] - sb[j]:+.2f} {ci(j)}"
            )
        print()


if __name__ == "__main__":
    main()
