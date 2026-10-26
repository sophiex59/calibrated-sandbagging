import glob
import sys

from inspect_ai.log import read_eval_log

PRICE = {"openai/gpt-6-sol": (10, 40), "openai/gpt-6.1-sol": (10, 40), "openai/gpt-5.5": (5, 30)}
tot = 0
for d in sys.argv[1:]:
    for f in sorted(glob.glob(d + "/**/*.eval", recursive=True)):
        l = read_eval_log(f, header_only=True)
        md = l.eval.metadata
        acc = l.results.scores[0].metrics["accuracy"].value if l.results else None
        n = l.results.total_samples if l.results else 0
        for m, u in l.stats.model_usage.items():
            pi, po = PRICE.get(m, (10, 40))
            c = (u.input_tokens * pi + u.output_tokens * po) / 1e6
            tot += c
            print(
                f"{d.split('/')[-1]:6s} {m:20s} {md['effort']:5s} {md['bench']:5s} {md['condition']:5s} n={n:3d} acc={acc} in/it={u.input_tokens / max(n, 1):.0f} out/it={u.output_tokens / max(n, 1):.0f} ${c:.3f} {l.status}"
            )
print(f"TOTAL ${tot:.3f}")
