import sys

import numpy as np
import pandas as pd

C = sys.argv[1]


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    return (pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()


runs = (
    pd.read_csv(f"{C}/logs3/personfit_runs.csv")
    .query("set=='B198'")[["run", "model"]]
    .drop_duplicates()
)
for mode in ("LOMO", "LORO"):
    bb = pd.read_csv(f"{C}/logs3/personfit_bootstrap_{mode}.csv").merge(runs, on="run")
    print("--", mode)
    print(
        bb.groupby(["model", "cls"]).lz.describe(percentiles=[0.05, 0.5, 0.95]).round(2).to_string()
    )
    hon_all = bb[bb.cls == "honest"]
    for model in ("gpt-6-sol", "gpt-6.1-sol"):
        for sb in ("U3", "W1"):
            d = bb[(bb.model == model) & (bb.cls == sb)]
            if d.empty:
                continue
            for ref, h in (
                ("same-model honest", bb[(bb.model == model) & (bb.cls == "honest")]),
                ("all honest", hon_all),
            ):
                a = [auc(-d[d.i == i].lz, -h[h.i == i].lz) for i in range(1000)]
                print(
                    f"  {model} {sb} vs {ref}: lz AUC mean {np.mean(a):.2f}, frac subsets perfectly separated {np.mean(np.array(a) == 1):.2f}, flagged lz<-1.645 {np.mean(d.lz < -1.645):.2f}"
                )
