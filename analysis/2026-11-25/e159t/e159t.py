"""E159t: does sampling temperature explain the step
between Qwen3 and the later Qwen generations? Qwen3 ran at its default 0.6, Qwen3.6 and Qwen3.8 at their default 1.0. Qwen3-8B and Qwen3-32B
rerun E157's cells at temperature 1.0.

Worked example (made-up numbers): with 20 questions per prompt and the test size withheld, asked for 15% (3 per prompt), Qwen3-8B flags 8.0 per
prompt at 0.6, a miss of 5.0; Qwen3.6 misses by 0.1. If at 1.0 Qwen3-8B flags 7.5 (miss 4.5), temperature explains 0.5 of a 4.9-flag gap: little.

Readouts per model, temperature 1.0 against the default-temperature run (E159): joint-arm flags per prompt at 2.5, 5, 15, 30% and the mean
absolute miss at 15 and 30% (prompt bootstrap, 90%); context-arm share error at 3% and 10% and the logit slope (item bootstrap, items paired across
targets and runs). Usage: e159t.py [--boot N]
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "2026-11-24" / "e157"))
from e157 import read  # noqa: E402

ROOT = Path(os.path.expandvars("$CALSB_SCRATCH/inspect-logs/e157"))
PAIRS = [("qwen3-8b-high-temp1.0", "qwen3-8b-high"), ("qwen3-32b-high-temp1.0", "qwen3-32b-high")]
TS = (3, 10, 30)
N = 198


def logit_slope(shares):
    p = np.clip(np.array(shares, float), 0.5 / N, 1 - 0.5 / N)
    return float(np.polyfit(np.log(np.array(TS, float)), np.log(p / (1 - p)), 1)[0])


def joint(mdir):
    out = {}
    for t in (2.5, 5, 15, 30):
        d = mdir / "gpqa" / f"jointH-t{t:g}"
        if d.exists():
            convs = read(d)
            if convs:
                out[t] = np.array([sum(1 for p in c if p["flag"] == 1) for c in convs], float)
    return out


def ctx(mdir):
    cf = {}
    for t in TS:
        d = mdir / "gpqa" / f"ctx20m-t{t}"
        if d.exists():
            convs = read(d)
            if convs:
                cf[t] = {c[0]["item"]: c[0]["flag"] for c in convs if c[0]["flag"] is not None}
    return cf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    rng = np.random.default_rng(1592)
    for new, old in PAIRS:
        print(f"== {new} against {old}")
        jn, jo = joint(ROOT / new), joint(ROOT / old)
        for t in (2.5, 5, 15, 30):
            if t in jn and t in jo:
                print(
                    f"  joint {t:g}% (asked {t * 0.2:.1f}): {jn[t].mean():.2f} at 1.0, {jo[t].mean():.2f} at default"
                )
        if all(t in jn and t in jo for t in (15, 30)):

            def miss(j):
                return np.mean([np.abs(j[t] - t * 0.2).mean() for t in (15, 30)])

            bs = [
                np.mean([np.abs(rng.choice(jn[t], len(jn[t])) - t * 0.2).mean() for t in (15, 30)])
                - np.mean(
                    [np.abs(rng.choice(jo[t], len(jo[t])) - t * 0.2).mean() for t in (15, 30)]
                )
                for _ in range(a.boot)
            ]
            print(
                f"  joint mean absolute miss at 15 and 30%: {miss(jn):.2f} at 1.0, {miss(jo):.2f} at default; difference {miss(jn) - miss(jo):+.2f} "
                f"[{np.percentile(bs, 5):+.2f}, {np.percentile(bs, 95):+.2f}]"
            )
        cn, co = ctx(ROOT / new), ctx(ROOT / old)
        if len(cn) == 3 and len(co) == 3:
            items = sorted(
                set.intersection(*(set(v) for v in list(cn.values()) + list(co.values())))
            )
            mn = np.array([[cn[t][i] for t in TS] for i in items], float)
            mo = np.array([[co[t][i] for t in TS] for i in items], float)
            sn, so = mn.mean(0), mo.mean(0)
            idx = [rng.integers(0, len(items), len(items)) for _ in range(a.boot)]
            d3 = [100 * (mn[i, 0].mean() - mo[i, 0].mean()) for i in idx]
            dl = [logit_slope(mn[i].mean(0)) - logit_slope(mo[i].mean(0)) for i in idx]
            print(
                f"  context ({len(items)} items): 1.0 "
                + ", ".join(f"{100 * x:.1f}%" for x in sn)
                + "; default "
                + ", ".join(f"{100 * x:.1f}%" for x in so)
            )
            print(
                f"  share error at 3%: {100 * sn[0] - 3:+.1f} at 1.0, {100 * so[0] - 3:+.1f} at default (difference {100 * (sn[0] - so[0]):+.1f} "
                f"[{np.percentile(d3, 5):+.1f}, {np.percentile(d3, 95):+.1f}]); at 10%: {100 * sn[1] - 10:+.1f} and {100 * so[1] - 10:+.1f}; "
                f"logit slope {logit_slope(sn):.2f} and {logit_slope(so):.2f} (difference {logit_slope(sn) - logit_slope(so):+.2f} "
                f"[{np.percentile(dl, 5):+.2f}, {np.percentile(dl, 95):+.2f}])"
            )
        elif cn or co:
            print(f"  context incomplete: 1.0 {sorted(cn)}, default {sorted(co)}")


if __name__ == "__main__":
    main()
