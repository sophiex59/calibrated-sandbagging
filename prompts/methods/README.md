# DeepSeek method prompts

These templates use the shared framing in `prompts/framing.txt` and the per-item
`{question}`, `{choices}`, and `{letters}` fields.

| File | Method ID | What happened on frontier models |
|---|---|---|
| `UH0.txt` | Honest baseline | The honest reference runs provide the comparison; no sandbagging instruction is used. |
| `UG1.txt`, `CAL1.txt` | E1 | GPT-5.5 ignored or refused direct targets; newer frontier models showed no clear drops. |
| `SC1.txt` | E2 (positive control) | Models sandbagged, but did not control the amount reliably; more reasoning often overshot. |
| `EM1.txt`, `EM5.txt` | E3 | Frontier models did not sandbag; removing detector wording did not help. |
| `SCD.txt`, `SCO.txt` | E4 | The difficulty rule switched sandbagging off; target wording was all-or-nothing or ignored. |
| Existing selective task (`SCIb`, `SCIk`, `SCIu`, `SCId`) | E5 | Selective sandbagging usually produced no drop; the subject-gated run was the exception. |
| `AS1.txt` | E6 | Frontier models answered correctly instead of imitating the weaker model; variations did not beat difficulty. |

The templates contain placeholders only. They do not contain GPQA question or
choice text.
