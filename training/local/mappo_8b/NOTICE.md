# Sources and attribution

This package is a new laptop-specific adaptation. It is not distributed by the
MMOA-RAG authors and does not replace their repository.

The following methods in `vendor/author_rewards.py` were extracted from
`LLaMA-Factory/src/llamafactory/train/ppo/trainer_qr_s_g.py` at commit
`6d78f7499f36862848e768713e0d64f02d241527` of
https://github.com/chenyiqun/MMOA-RAG :
`normalize_answer_final`, `get_rewards`, `get_generator_punish`,
`get_qr_punish`, `get_selector_duplicate_reward`.
`vendor/normalize_answers.py` and `vendor/normalize_text.py` come from that
commit's same directory. The trainer header attributes inspiration to TRL,
Copyright 2024 HuggingFace Inc., licensed under Apache License 2.0.
See https://www.apache.org/licenses/LICENSE-2.0 for the license terms.
The reward class extraction changes its enclosing class name and imports,
not the method bodies. The normalization modules are copied unchanged.

`vendor/contriever_local.py` and `vendor/selector_parsing.py` are copies of the
user's supplied working scripts from `mappo_local_code.zip`.

Technical references:
- https://huggingface.co/docs/trl/v0.9.6/ppo_trainer
- https://huggingface.co/docs/peft/v0.12.0/en/package_reference/peft_model
- https://docs.pytorch.org/docs/2.7/autograd.html

Changes to the original workflow, metrics and algorithm are listed explicitly
in README.md. The custom implementation must not be described as an exact
paper reproduction or as empirically validated MAPPO performance.
