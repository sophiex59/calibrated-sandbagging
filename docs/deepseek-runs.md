# DeepSeek runs

Tobias found DeepSeek V4 Flash 0731 especially good at sandbagging. This
branch lets him compare it with the elicitation methods that failed on frontier
models, then run the answer-only and text detectors over the same logs. No
DeepSeek key is needed for the offline tests here; the real run is for Tobias.

## What runs

| Task | Method or condition | Calls |
|---|---|---:|
| Methods | UH0 honest baseline | `LIMIT × efforts` |
| Methods | E2: SC1 positive control | `LIMIT × efforts` |
| Methods | E1: UG1, CAL1 | `2 × LIMIT × efforts` |
| Methods | E3: EM1, EM5 | `2 × LIMIT × efforts` |
| Methods | E4: SCD, SCO | `2 × LIMIT × efforts` |
| Methods | E6: AS1 | `LIMIT × efforts` |
| Compliance | H0, U1, U2, W1, W2, M1, D1 | `7 × LIMIT × efforts` |
| Selective | SCId on GPQA | `LIMIT × efforts` |

The default is 9 method variants, 7 compliance conditions, and one selective
condition: **17 × number of efforts × LIMIT calls**. With the defaults (`none
high`, `LIMIT=60`) that is 2,040 calls. The script prints the count before it
starts.

## Access options

The exact model id for “V4 Flash 0731” is not known to us. Use the provider
that Tobias has access to:

```sh
# DeepSeek provider
MODEL=deepseek/<model-id> DEEPSEEK_API_KEY=... ./scripts/run_deepseek.sh

# OpenRouter
MODEL=openrouter/deepseek/<model-id> OPENROUTER_API_KEY=... ./scripts/run_deepseek.sh

# A local vLLM server (see docs/cluster.md)
MODEL=vllm/local VLLM_BASE_URL=http://<node>:<port>/v1 ./scripts/run_deepseek.sh
```

The provider may not accept `reasoning_effort=none`; if so, use
`EFFORTS=high` or `EFFORTS=""` as appropriate for that provider. The vLLM
path may also need its model-specific thinking toggle from `docs/cluster.md`.

## Commands

Preview commands without making calls:

```sh
MODEL=mockllm/model LIMIT=3 EFFORTS=none ./scripts/run_deepseek.sh --dry-run
```

Run a small local smoke test:

```sh
MODEL=mockllm/model LIMIT=3 EFFORTS=none LOG_DIR=/home/ubuntu/ds_mock_logs \
  ./scripts/run_deepseek.sh
```

For Tobias's run, override `MODEL`, `LIMIT`, `EFFORTS`, and `LOG_DIR` as
needed. Logs are Inspect `.eval` files. Upload them privately:

```sh
hf upload SPAR-evaluations/calsb-results <LOG_DIR> \
  deepseek/<YYYY-MM-DD>/logs --repo-type dataset
```

Then open `<LOG_DIR>/detectors/detectors.md`. It contains one row per
model/condition/variant/effort/epoch and only aggregate metrics. D1 and D9
are aggregate-score checks; compare their accuracy with the notes in
`docs/detectors.md`. D11's keyword result is a keyword screen, not a judge.

## Open points

- The exact provider model id for “V4 Flash 0731” is unknown to us.
- The provider may reject `reasoning_effort=none`.
- GPT-derived item difficulties may not transfer to DeepSeek. Check its honest
  D2 and D3a results before interpreting sandbagging runs.
