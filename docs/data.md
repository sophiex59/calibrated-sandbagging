# Where data lives

> **Public readers:** the Modal volume and the Hugging Face dataset described here are private (they contain benchmark question text). This page records how the team stored data; the code in this repository does not need them.

Git holds code, prompts, small summary tables and figures only (see CONTRIBUTING). Everything else goes to one of two places:

| What | Where | Why |
|---|---|---|
| Raw Inspect logs from Modal runs | Modal volume `calsb-logs` (`modal volume get calsb-logs <path>`) | Runs write there directly |
| Logs, per-item tables and input snapshots worth keeping or sharing (e.g. the Epoch AI archive) | Private HF dataset `SPAR-evaluations/calsb-results` | Versioned and shareable; one folder per experiment |

Both must stay **private**: Inspect logs contain GPQA question text, and the [GPQA authors](https://github.com/idavidrein/gpqa) ask that examples not be posted online.

## HF dataset layout

```
<experiment>/<YYYY-MM-DD>/
  logs/      Inspect .eval files
  tables/    per-item / per-run CSV or JSONL derived from the logs
  inputs/    external snapshots, download date in the filename
  README.md  git commit SHA, command, models, anything odd
```

Upload and download (needs a token with access to the `SPAR-evaluations` org; `hf auth login`):

```sh
hf upload SPAR-evaluations/calsb-results ./logs tobias/2026-10-18/logs --repo-type dataset
hf download SPAR-evaluations/calsb-results --repo-type dataset --include "tobias/2026-10-18/*" --local-dir hf_data/
```

`hf_data/` is gitignored. Analysis scripts read logs from `CALSB_LOG_DIR`.
