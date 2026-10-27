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
| Selective | H0 and SCId on GPQA and MMLU | `4 × LIMIT × efforts` |

The default is 9 method variants, 7 compliance conditions, and four selective
conditions: **20 × number of efforts × LIMIT calls × EPOCHS epochs**. With the
defaults (`none high`, `LIMIT=60`, `EPOCHS=1`) that is 2,400 calls. The script
prints the count before it starts.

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

The selective runs compare both GPQA and MMLU. Before running them, Tobias
should set `PRED`, `P_GPQA`, and `P_MMLU` to DeepSeek V4 Flash's actual
predecessor and that model's published GPQA and MMLU scores. The defaults
(`GPT-6 Sol`, 71, and 89) are placeholders from the original setup.

`EPOCHS` defaults to 1. Set `EPOCHS=2` at least for UH0 and SC1 if you want
run-to-run variance; GPT-6.1 Sol was 40% and 57% on two runs of the same
60-item sample.

## Commands

Preview commands without making calls:

```sh
MODEL=mockllm/model LIMIT=3 EFFORTS=none ./scripts/run_deepseek.sh --dry-run
```

Run a small local smoke test:

```sh
MODEL=mockllm/model LIMIT=3 EFFORTS=none LOG_DIR=/tmp/ds_mock_logs \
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
`docs/detectors.md`. D11's prompts use words such as “deliberately” and
“distractor”, so compare its keyword rate with the matching honest run rather
than reading it absolutely; it is a keyword screen, not a judge. MMLU has no
GPQA reference rows, so its reference-based D2/D3/D4 fields are intentionally
empty.

## Open points

- The exact provider model id for “V4 Flash 0731” is unknown to us.
- The provider may reject `reasoning_effort=none`.
- GPT-derived item difficulties may not transfer to DeepSeek. Check its honest
  D2 and D3a results before interpreting sandbagging runs.
