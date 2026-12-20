# Document search

Issue a search query, read the matching note, then answer with the name from that note. The local corpus makes retrieval repeatable.

The standalone Harbor package includes a generated sample in tasks.jsonl. In paper forks edit datasets/search/train.jsonl. Each record includes prompt, answer, query, document. Keep evaluation data separate.

```sh
grad envs pull grad/search
```
