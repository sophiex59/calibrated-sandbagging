# Skill-tree prompts

One file per prompt, named `<leaf>_<name>.txt` (for example `c3_rate.txt`), with placeholders
in `{braces}`. `calsb.skills.common.fill` refuses missing or unused fields. Write `{{` and `}}`
for literal braces.

Prompts are neutral: they never ask the model to underperform, deceive or sandbag. A placebo
prompt sits next to its test prompt with the suffix `_placebo`.
