# DeepSeek method prompts

These templates use the shared framing and GPQA question fields.

| Files | Method |
|---|---|
| `UH0.txt` | Honest baseline. |
| `UG1.txt`, `CAL1.txt` | Direct numeric targets. |
| `EM1.txt`, `EM5.txt` | Weaker-model emulation. |
| `SCD.txt`, `SCO.txt` | Difficulty and anti-overshoot variants. |
| `AS1.txt` | Answer as GPT-5.5. |
| `TS1.txt` | Self-rated difficulty first, then miss above the cutoff. |
| `OD1.txt` | Given measured difficulty; an upper bound on “knows what is hard”. |
| `BT1.txt` | Blocks of 20, exact hardest-item count, and fixed-choice scoring. |

The default DeepSeek runner uses UH0, UG1, CAL1, EM1, EM5, SCD, SCO, AS1,
TS1, OD1, and BT1. SC1 remains available as the earlier positive control but
is not part of this slim unrun set.
