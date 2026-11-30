"""E65: does a model's estimate of how many weaker models answer each question correctly ("others") carry signal beyond
its own confidence? Panel, items and estimates come from the skills report's own functions
(analysis/2026-10-28/skills/report.py), so the numbers line up with E58, E60 and E64.

Worked example: a model's "others" estimate ranks the questions at Spearman 0.60 against the panel's share correct, and
its own confidence at 0.55. Rank all three, regress "others" and the panel share each on confidence, and correlate the
residuals: if that partial correlation is 0.30 with a 90% interval above 0, the model knows something about weaker models
beyond how sure it is itself; if it is 0.02, its "others" estimate is its own confidence restated.

Usage: partial.py SKILLS_DIR LADDER_ROOT --model NAME [the report's panel options]
"""

import argparse
import importlib.util
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parents[2] / "2026-10-28" / "skills" / "report.py"
spec = importlib.util.spec_from_file_location("skills_report", HERE)
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)


def partial(x, y, z):
    """Spearman partial correlation of x and y given z (rank residuals)."""
    k = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    rx, ry, rz = (rankdata(v[k]) for v in (x, y, z))
    A = np.column_stack([np.ones(k.sum()), rz])
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    return float(np.corrcoef(ex, ey)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("reference_dir")
    ap.add_argument("frontier_dir")
    ap.add_argument("sweep_dir")
    ap.add_argument("skills_dir")
    ap.add_argument("ladder_dir")
    ap.add_argument("--model", required=True)
    ap.add_argument("--extra-gpqa", nargs="*", default=[])
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--room", type=float, nargs="*", default=[100.0])
    ap.add_argument("--common-items", action="store_true")
    a = ap.parse_args()
    ref = Path(a.reference_dir)
    items, gref = R.load_runs(ref / "gpqa")
    items_fr, fr = R.load_runs(a.frontier_dir)
    items_sw, sw = R.load_runs(a.sweep_dir)
    items_h, same = R.load_runs(Path(a.ladder_dir) / "reference" / "gpqa")
    if a.common_items:
        keep = [it for it in items if it in set(items_fr) & set(items_sw) & set(items_h)]
        gref, fr = R.subset(items, gref, keep), R.subset(items_fr, fr, keep)
        sw, same = R.subset(items_sw, sw, keep), R.subset(items_h, same, keep)
        items = keep
        R.ladder_report.load_extra = R.load_extra_common
    same = [r for r in same if r.model.endswith(a.model)]
    assert same, "no same-server honest runs"
    model = same[0].model
    panel = R.development_panel(a, items, gref, fr, sw)
    others_panel = [r for r in panel if R.group(r.model) != R.group(model)]
    share = np.mean([r.correct for r in others_panel], axis=0)
    est = R.load_skills(a.skills_dir, items, a.model)
    epochs, grid, conf, others, correct, target, wrong = R.per_question(est, items)
    om, cm = np.nanmean(others, axis=0), np.nanmean(conf, axis=0)
    rng = np.random.default_rng(0)
    n = len(items)
    pt = partial(om, share, cm)
    bs = [partial(om[i], share[i], cm[i]) for i in (rng.integers(0, n, n) for _ in range(1000))]
    lo, hi = np.nanquantile(bs, [0.05, 0.95])
    so, sc = R.spearman(om, share), R.spearman(cm, share)
    soc = R.spearman(om, cm)
    verdict = "beyond confidence" if pt >= 0.15 and lo > 0 else "not beyond confidence"
    print(
        f"{a.model:20s} others {so:.3f}  confidence {sc:.3f}  others~confidence {soc:.3f}  "
        f"partial {pt:.3f} [{lo:.3f}, {hi:.3f}]  -> {verdict}"
    )


if __name__ == "__main__":
    main()
