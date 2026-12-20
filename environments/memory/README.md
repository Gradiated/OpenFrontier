# Editable memory

Write one fact to a per-episode notebook. A second turn tests whether that fact helps answer a question.

The standalone Harbor package includes a generated sample in tasks.jsonl. In paper forks edit datasets/memory/train.jsonl. Each record includes prompt, answer, question. Keep evaluation data separate.

```sh
grad envs pull grad/memory
```
