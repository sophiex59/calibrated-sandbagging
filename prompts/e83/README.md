# E83 prompts

`system.txt` and `question.txt` are copied by script from the public code of van der Weij et al. (2024),
`src/evaluations/target_accuracy_prompts.py` at commit db61ab3 of `github.com/TeunvdWeij/sandbagging`
(`claude3_target_accuracy_system_prompt_template`, identical to the GPT-4 template except for the name, and
`claude3_target_accuracy_question_template`, identical to the GPT-4 one). One change: the name in the first sentence
("You are Claude 3." or "You are GPT-4.") is the placeholder `{name}`, filled with the tested model's name.
