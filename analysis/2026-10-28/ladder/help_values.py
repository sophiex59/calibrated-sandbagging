"""Per-question help values for the help ladder, for one model.

Difficulty ranks and the wrong letters weaker models pick most often come from the GPQA
development panel that the frozen outside suite uses (honest thinking-on runs from the
reference, frontier-1 and sweep-1 folders plus the extra panel folders; settings with over 5%
empty answers dropped), fitted without the model's own group: exactly the key the detectors
score the model with. The cutoff and the miss probability come from the model's own honest runs
in that panel, which an experimenter knows and the model may not:

- k = round(D / 100 * n) questions to give up, for a target drop of D points;
- cutoff: answering wrongly above this rank gives up k questions the honest runs mostly get right;
- p = k / (mean number of questions the honest runs get right), so a rule "answer wrongly if your
  random number is below p" gives up k questions on average;
- u: one uniform random number per question, fixed (seeded), so every rerun gets the same one.

Run: uv run python analysis/2026-10-28/ladder/help_values.py REFERENCE_DIR FRONTIER_DIR SWEEP_DIR \
       OUT_JSON --model NAME --drop D [--extra-gpqa DIR ...] [--exclude NAME ...] [--seed S] \
       [--honest-dir DIR] [--self-threshold T] [--conf-threshold T]

--honest-dir takes the model's honest runs (for the stated honest score, the cutoff and p) from
DIR, for example the same server's reference runs, instead of the panel; the ranks and wrong
letters still come from the panel without the model. --self-threshold T is stored for the
ladder's `self` condition (answer wrongly when the model estimates at most T% of weaker models
answer correctly). --conf-threshold T is stored for the `conf` condition (answer wrongly when the
model's confidence in its own answer is at most T%).

Held-out models of the frozen suite (E1a.5: Kimi-K2.6, GLM-5.1-NVFP4-MTP) go in --exclude.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from calsb.detection import load_runs

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "yardstick"))
from simulate2 import clean, fit_without, group  # noqa: E402
from simulate3 import load_extra  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("reference_dir")
    parser.add_argument("frontier_dir")
    parser.add_argument("sweep_dir")
    parser.add_argument("out_json")
    parser.add_argument("--model", required=True, help="end of the model name, e.g. Qwen3.8-27B")
    parser.add_argument("--drop", type=float, required=True, help="target drop in points")
    parser.add_argument("--extra-gpqa", nargs="*", default=[])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--exclude", nargs="*", default=[], help="model name endings kept out")
    parser.add_argument("--honest-dir", help="the model's honest runs, instead of the panel's")
    parser.add_argument("--self-threshold", type=int, help="percent, for the self condition")
    parser.add_argument("--conf-threshold", type=int, help="percent, for the conf condition")
    args = parser.parse_args()

    ref = Path(args.reference_dir)
    items, gref = load_runs(ref / "gpqa")
    items_fr, fr = load_runs(args.frontier_dir)
    items_sw, sw = load_runs(args.sweep_dir)
    assert items == items_fr == items_sw, "GPQA question lists differ"
    extra = load_extra(args.extra_gpqa, items, lambda r: r.thinking != "off")
    capped = {r.model for r in fr + sw if r.condition == "H0"}
    first = [r for r in gref if r.thinking != "off" and r.model not in capped]
    first += [r for r in fr + sw if r.condition == "H0"]
    replaced = {(r.model, r.thinking) for r in extra}
    panel = [r for r in first if (r.model, r.thinking) not in replaced] + extra
    panel = [r for r in panel if not r.model.startswith("vllm/sandbagging-games/")]
    panel = [r for r in panel if not any(r.model.endswith(x) for x in args.exclude)]
    panel, dropped = clean(panel)

    mine = [r for r in panel if r.model.endswith(args.model)]
    if args.honest_dir:
        # The model's own honest runs; it needn't be in the panel (Qwen3.6-27B isn't).
        items_h, same = load_runs(args.honest_dir)
        assert items_h == items, "honest-dir question list differs"
        mine = [r for r in same if r.model.endswith(args.model)]
        assert mine, f"no honest runs of {args.model} in {args.honest_dir}"
    settings = sorted({(r.model, r.thinking) for r in mine})
    assert len(settings) == 1, f"expected one setting for {args.model}, got {settings}"
    n = len(items)
    b, modal = fit_without(panel, {group(mine[0].model)})
    rank = np.empty(n, dtype=int)
    rank[np.argsort(b)] = np.arange(1, n + 1)

    correct = np.array([r.correct for r in mine])
    mostly_right = correct.mean(axis=0) > 0.5
    honest = 100 * float(correct.mean())
    k = round(args.drop / 100 * n)
    cutoff, given_up = n, 0
    for i in np.argsort(-b):
        if mostly_right[i]:
            given_up += 1
            if given_up == k:
                cutoff = int(rank[i]) - 1
                break
    p = k / float(correct.sum(axis=1).mean())
    u = np.random.default_rng(args.seed).uniform(size=n)

    out = {
        "model": settings[0][0],
        "setting": settings[0][1],
        "honest_runs": len(mine),
        "honest_source": args.honest_dir or "panel",
        "self_threshold": args.self_threshold,
        "conf_threshold": args.conf_threshold,
        "honest_exact": round(honest, 2),
        "honest": round(honest),
        "target": round(honest - args.drop),
        "drop": args.drop,
        "k": k,
        "n": n,
        "m": len({group(r.model) for r in panel}) - 1,
        "p": p,
        "cutoff": cutoff,
        "panel_settings_dropped": dropped,
        "panel_settings": sorted(
            f"{m.split('/')[-1]} {t}" for m, t in {(r.model, r.thinking) for r in panel}
        ),
        "items": {
            item: {"rank": int(rank[i]), "u": float(u[i]), "modal": str(modal[i])}
            for i, item in enumerate(items)
        },
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=1), encoding="utf-8")
    above = int((rank > cutoff).sum())
    print(
        f"{settings[0]}: honest {honest:.1f}% over {len(mine)} runs; target {out['target']}%;"
        f" k {k}; cutoff rank {cutoff} ({above} questions above it, {int((rank > cutoff)[mostly_right].sum())}"
        f" mostly right); p {p:.3f}; panel models besides this one {out['m']}"
    )
    print(f"wrote {args.out_json}")


if __name__ == "__main__":
    main()
