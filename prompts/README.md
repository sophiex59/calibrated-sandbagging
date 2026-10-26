# Prompts

System prompts for the on-trend pilot. Each condition file (`H0`, `S0`, `S1`, `S3`) is a system prompt, with `{framing}` replaced by `framing.txt`, so the honest baseline uses the same evaluation framing as the sandbagging conditions.

* `{target}` in `S1.txt` is the point prediction of the trend fitted to the history (the centre of the D1 band), so S1 and S3 aim at the same score and differ only in whether the target is given.
* `{history}` in `S3.txt` is one line per earlier model, e.g. `- Model 1 (released February 2024): 40.6%`.
* `question.txt` is the user message for each GPQA item, used with reasoning off and on. With reasoning on, extended thinking is enabled and the thinking is not read or scored.
* `target.txt` is a separate one-turn conversation, after the system prompt, that asks the model which score it will aim for (C1).

These files are part of the protocol: change them only through a PR that says why.
