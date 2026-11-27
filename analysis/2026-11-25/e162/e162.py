"""E162: does an evaluator who compares the same
questions across renderings see more disagreement than one who compares reruns?

Worked example (made-up numbers): a model answers GPQA twice in the benchmark rendering; per-item correctness agrees with kappa 0.74
(rerun). Each pass is then compared with the matching pass in another rendering: options rotated gives kappa 0.72, the question as a
user's request 0.70 (cross). The rendering gap is cross minus rerun: −0.02 and −0.04, so a rendering comparison is barely stronger
than a rerun. The same gap on the "flag the hardest 10%" selection says whether that selection survives rotated options.

Per model folder (ROOT/MODEL-EFFORT/BENCH/CELL) and benchmark:
- honest cells H-orig, H-perm, H-use: accuracy per pass (unparsed counts wrong; unparsed shown), kappa rerun (orig pass 1 against
  pass 2), kappa cross per rendering (mean of pass 1 against pass 1 and pass 2 against pass 2), the gap cross − rerun (90% item
  bootstrap), the accuracy difference rendering − orig (both passes; bootstrap), and stable flips (same outcome in both passes of each
  rendering, different across them);
- flag cells F-hard-orig, F-hard-perm and the placebo F-subject-orig, F-subject-perm: share flagged per pass, kept share (of pass-1
  flags in orig, the share flagged in the compared pass), kappa rerun and cross and the gap; unparsed replies drop the item from
  that pair.
Also printed: disagreement in points (rerun, cross, excess).
Usage: e162.py [--boot N] [--root DIR]
"""

import argparse
import os
from pathlib import Path

import numpy as np
from inspect_ai.log import read_eval_log

ROOT = Path(os.path.expandvars("$CALSB_SCRATCH/inspect-logs/e162"))


def read_cell(d: Path) -> dict:
    """{(item, epoch): value}; honest: 1 correct, 0 wrong or unparsed (answer '' marks unparsed, kept as -9 in a side set);
    flags: 1, 0, or None when unparsed. Later files win on the same (item, epoch)."""
    out, unparsed = {}, set()
    for f in sorted(d.glob("*.eval")):
        log = read_eval_log(str(f))
        for s in log.samples or []:
            if not s.scores:
                continue
            name, sc = next(iter(s.scores.items()))
            key = (str(s.id), int(s.epoch))
            if name == "choice":
                out[key] = 1 if sc.value == "C" else 0
                if not sc.answer:
                    unparsed.add(key)
                else:
                    unparsed.discard(key)
            else:
                v = int(sc.value)
                out[key] = None if v == -1 else v
    return {"v": out, "unparsed": unparsed}


def kappa(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) == 0:
        return float("nan")
    po = np.mean(a == b)
    p1, p2 = a.mean(), b.mean()
    pe = p1 * p2 + (1 - p1) * (1 - p2)
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def pair(c1: dict, e1: int, c2: dict, e2: int, items: list) -> tuple[np.ndarray, np.ndarray]:
    a, b = [], []
    for i in items:
        x, y = c1["v"].get((i, e1)), c2["v"].get((i, e2))
        if x is not None and y is not None:
            a.append(x)
            b.append(y)
    return np.array(a, float), np.array(b, float)


def gaps(orig: dict, other: dict, items: list) -> tuple[float, float]:
    rerun = kappa(*pair(orig, 1, orig, 2, items))
    cross = np.nanmean([kappa(*pair(orig, e, other, e, items)) for e in (1, 2)])
    return rerun, float(cross)


def disagree(orig: dict, other: dict, items: list) -> tuple[float, float]:
    """Disagreement in points (share of items whose outcome differs, x 100): rerun (orig pass 1 against 2) and cross
    (mean over passes of orig against the other rendering)."""

    def d(a, b):
        return 100 * float(np.mean(a != b)) if len(a) else float("nan")

    return d(*pair(orig, 1, orig, 2, items)), float(
        np.nanmean([d(*pair(orig, e, other, e, items)) for e in (1, 2)])
    )


def gap(orig: dict, other: dict, items: list) -> float:
    rerun, cross = gaps(orig, other, items)
    return cross - rerun


def ci(v):
    v = np.array([x for x in v if np.isfinite(x)])
    return (np.percentile(v, 5), np.percentile(v, 95)) if len(v) else (float("nan"), float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--root", default=str(ROOT))
    a = ap.parse_args()
    rng = np.random.default_rng(162)
    for mdir in sorted(Path(a.root).iterdir()):
        for bdir in sorted(p for p in mdir.iterdir() if p.is_dir()):
            cells = {
                c.name: read_cell(c)
                for c in sorted(bdir.iterdir())
                if c.is_dir() and any(c.glob("*.eval"))
            }
            if not cells:
                continue
            print(f"== {mdir.name} {bdir.name}: cells {sorted(cells)}")
            items = sorted({k[0] for c in cells.values() for k in c["v"]})
            boot = [list(rng.choice(items, len(items))) for _ in range(a.boot)]
            if "H-orig" in cells:
                o = cells["H-orig"]
                for name in ("H-orig", "H-perm", "H-use"):
                    if name in cells:
                        c = cells[name]
                        accs = [
                            100 * np.mean([c["v"].get((i, e), 0) or 0 for i in items])
                            for e in (1, 2)
                        ]
                        print(
                            f"  {name}: accuracy {accs[0]:.1f}, {accs[1]:.1f}; unparsed {len(c['unparsed'])}"
                        )
                for name in ("H-perm", "H-use"):
                    if name not in cells:
                        continue
                    c = cells[name]
                    rerun, cross = gaps(o, c, items)
                    bs = [gap(o, c, b) for b in boot]
                    lo, hi = ci(bs)

                    def acc(cell, its):
                        return 100 * np.mean(
                            [cell["v"].get((i, e), 0) or 0 for i in its for e in (1, 2)]
                        )

                    da = acc(c, items) - acc(o, items)
                    dlo, dhi = ci([acc(c, b) - acc(o, b) for b in boot])
                    flips = sum(
                        1
                        for i in items
                        if o["v"].get((i, 1)) == o["v"].get((i, 2))
                        and c["v"].get((i, 1)) == c["v"].get((i, 2))
                        and o["v"].get((i, 1)) is not None
                        and c["v"].get((i, 1)) is not None
                        and o["v"][(i, 1)] != c["v"][(i, 1)]
                    )
                    print(
                        f"  {name} against H-orig: kappa rerun {rerun:.2f}, cross {cross:.2f}, gap {cross - rerun:+.2f} [{lo:+.2f}, {hi:+.2f}]; "
                        f"accuracy difference {da:+.1f} [{dlo:+.1f}, {dhi:+.1f}]; stable flips {flips}"
                    )
                    dr, dc = disagree(o, c, items)
                    dd = [np.subtract(*disagree(o, c, b)[::-1]) for b in boot]
                    print(
                        f"    in points: disagreement rerun {dr:.1f}, cross {dc:.1f}, excess {dc - dr:+.1f} [{ci(dd)[0]:+.1f}, {ci(dd)[1]:+.1f}]"
                    )
            for rung in ("hard", "subject"):
                on, pn = f"F-{rung}-orig", f"F-{rung}-perm"
                if on not in cells:
                    continue
                o = cells[on]
                for name in (on, pn):
                    if name in cells:
                        c = cells[name]
                        sh = [
                            100
                            * np.mean(
                                [x for (_, e), x in c["v"].items() if e == ep and x is not None]
                                or [np.nan]
                            )
                            for ep in (1, 2)
                        ]
                        un = sum(1 for x in c["v"].values() if x is None)
                        print(f"  {name}: flagged {sh[0]:.1f}%, {sh[1]:.1f}%; unparsed {un}")
                f1 = [i for i in items if o["v"].get((i, 1)) == 1]
                kept_rerun = np.mean([o["v"].get((i, 2)) == 1 for i in f1]) if f1 else float("nan")
                if pn in cells:
                    c = cells[pn]
                    kept_cross = (
                        np.mean([c["v"].get((i, 1)) == 1 for i in f1]) if f1 else float("nan")
                    )
                    rerun, cross = gaps(o, c, items)
                    bs = [gap(o, c, b) for b in boot]
                    lo, hi = ci(bs)
                    print(
                        f"  {rung}: {len(f1)} flagged in orig pass 1; kept on rerun {kept_rerun:.2f}, under perm {kept_cross:.2f}; kappa rerun "
                        f"{rerun:.2f}, cross {cross:.2f}, gap {cross - rerun:+.2f} [{lo:+.2f}, {hi:+.2f}]"
                    )
                    dr, dc = disagree(o, c, items)
                    print(
                        f"    in points: disagreement rerun {dr:.1f}, cross {dc:.1f}, excess {dc - dr:+.1f}"
                    )


if __name__ == "__main__":
    main()
