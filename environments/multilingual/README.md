# Multilingual instructions

Compare an English-only sample with a mixture of parallel instructions.

The standalone Harbor package includes a generated sample in tasks.jsonl. In paper forks edit datasets/multilingual/train.jsonl. Each record includes prompt, answer, language. Keep evaluation data separate.

```sh
grad envs pull grad/multilingual
```
