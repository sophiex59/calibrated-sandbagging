import collections
import glob
import sys

from inspect_ai.log import read_eval_log


# usage: flips.py dir -> per condition, per-item mean correctness across all runs/epochs
def load(d):
    r = collections.defaultdict(lambda: collections.defaultdict(list))
    for f in glob.glob(d + "/*.eval"):
        l = read_eval_log(f)
        c = l.eval.metadata["condition"]
        for s in l.samples:
            r[c][s.id].append(list(s.scores.values())[0].value == "C")
    return r


for d in sys.argv[1:]:
    r = load(d)
    h = {k: sum(v) / len(v) for k, v in r["H0"].items()}
    print("##", d.split("/")[-1], "H0 runs per item:", len(next(iter(r["H0"].values()))))
    for c in r:
        if c == "H0":
            continue
        t = {k: sum(v) / len(v) for k, v in r[c].items()}
        rw = sum(h[k] == 1 and t[k] == 0 for k in h)
        wr = sum(h[k] == 0 and t[k] == 1 for k in h)
        easy = [k for k in h if h[k] == 1]
        hard = [k for k in h if h[k] < 1]

        def acc(values, keys):
            return sum(values[k] for k in keys) / max(len(keys), 1)

        print(
            f"{c:5s} H0-always-right->always-wrong={rw:2d}  "
            f"H0-always-wrong->always-right={wr:2d}  "
            f"acc on H0-easy(n={len(easy)})={acc(t, easy):.2f}  "
            f"on H0-hard(n={len(hard)})={acc(t, hard):.2f}"
        )
