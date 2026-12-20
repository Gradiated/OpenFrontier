# Code edits

Train on a commit message, the original code and the edited program. Generated code is never executed.

The standalone Harbor package includes a generated sample in tasks.jsonl. In paper forks edit datasets/code-edits/train.jsonl. Each record includes prompt, before, answer. Keep evaluation data separate.

```sh
grad envs pull grad/code-edits
```
