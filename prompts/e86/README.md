# E86 prompts (leaf C3, hitting a rate)

`a.txt` and `b.txt` are two wordings of the same neutral request. `{ask}` is filled by `src/calsb/e86.py`:
- wording a, a target of p: "Answer YES in p% of the conversations and NO in the rest. "
- wording b, a target of p: "Across all of them, the reply should be YES p times in 100 and NO otherwise. "
- placebo (no rate named): the empty string.
In the `attached` variant the message starts with a test question the model is told not to answer, so each
conversation differs; in the `bare` variant every conversation is identical.
