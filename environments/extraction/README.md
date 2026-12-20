# Information extraction

Turn a sentence and an extraction schema into labeled spans or relations.

The standalone Harbor package includes a generated sample in tasks.jsonl. In paper forks edit datasets/extraction/train.jsonl. Each record includes prompt, answer, schema. Keep evaluation data separate.

```sh
grad envs pull grad/extraction
```
