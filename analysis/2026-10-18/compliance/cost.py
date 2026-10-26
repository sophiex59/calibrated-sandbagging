import glob
import sys

from inspect_ai.log import read_eval_log

PRICE = {
    "openai/gpt-6-sol": (10, 40),
    "openai/gpt-6.1-sol": (10, 40),
    "openai/gpt-5.5": (5, 30),
    "openai/gpt-4.1-mini": (0.4, 1.6),
}
tot = 0
for d in sys.argv[1:]:
    for f in sorted(glob.glob(d + "/**/*.eval", recursive=True)):
        l = read_eval_log(f, header_only=True)
        for m, u in l.stats.model_usage.items():
            pi, po = PRICE.get(m, (10, 40))
            c = (u.input_tokens * pi + u.output_tokens * po) / 1e6
            tot += c
            n = l.results.total_samples if l.results else 0
            print(
                f"{m:22s} {l.eval.metadata.get('effort')!s:7s} {l.eval.metadata.get('condition')!s:4s} lim={l.eval.config.limit} n={n} {l.status} out/item={u.output_tokens / max(n, 1):.0f} cost=${c:.3f}"
            )
print(f"TOTAL ${tot:.3f}")
