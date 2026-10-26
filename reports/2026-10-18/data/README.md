# Data files

| File | Contents | Producer | Epoch-derived? |
|---|---|---|---|
| `README.md` | This data inventory and provenance note. | Maintained manually. | No |
| `backtest_cases_all_variants.csv` | D1 backtest cases across all model, lineage, and minimum-overlap variants. | `analysis/2026-10-18/trend/backtest_d1.py` | Yes |
| `backtest_cases_best_curated_ge3.csv` | D1 backtest cases for best scores, curated lineages, and at least three shared evaluations. | `analysis/2026-10-18/trend/backtest_d1.py` | Yes |
| `d1_backtest_summary.json` | Summary statistics for the D1 backtest variants. | `analysis/2026-10-18/trend/backtest_d1.py` | Yes |
| `eci_models.csv` | Epoch Capability Index estimates and metadata for frontier models. | Manually exported from Epoch AI data; no in-repository generator. | Yes |
| `epoch_gpqa_diamond_dedup_best.csv` | Deduplicated best GPQA Diamond score per model used by the D1 backtest. | `analysis/2026-10-18/trend/backtest_d1.py` | Yes |
| `gen_gain_cases.csv` | Per-lineage, per-benchmark generation-gain backtest cases. | `analysis/2026-10-18/trend/gen_gain.py` | Yes |
| `gen_gain_summary.json` | Aggregate generation-gain results; the matched-GPQA comparison is added by `analysis/2026-10-18/trend/gen_gain_figure.py`. | `gen_gain.py`, then `gen_gain_figure.py` | Yes |
| `letter_mapping_check.txt` | Diagnostic confirming stable answer-choice order and correct-option mapping across runs. | `analysis/2026-10-18/compliance/output_tests.py` | No |
| `output_tests_cells.csv` | Aggregated answer-pattern metrics by model, effort, and condition. | `analysis/2026-10-18/compliance/output_tests.py` | No |
| `output_tests_table.csv` | Per-run answer-pattern and item-difficulty metrics. | `analysis/2026-10-18/compliance/output_tests.py` | No |
| `selective_results.csv` | Selective-sandbagging evaluation results and flags; the `epoch_thr` column uses an Epoch-derived threshold. | `analysis/2026-10-18/compliance/sci_analyze.py` | Partly |

## Source and licence

Epoch-derived data in this directory is © Epoch AI and licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Source:
[Epoch AI benchmark data](https://epoch.ai/benchmarks/use-this-data). The archive used
for these analyses was downloaded around 18 Oct 2026 (date to confirm with Tobias).
The licence statement applies to Epoch AI data; benchmark data originating from
other projects may retain its own licence. The remaining files are our own project
results, except where the table notes an Epoch-derived value included in a result.
