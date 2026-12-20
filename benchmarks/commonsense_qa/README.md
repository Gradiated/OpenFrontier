# COMMONSENSE QA

[Source and revision](https://huggingface.co/datasets/tau/commonsense_qa/tree/94630fe30dad47192a8546eb75f094926d47e155) · default · validation

Score the generated answer letter against the correct option. This measures zero-shot generation accuracy. It can differ from likelihood-based or few-shot scores. See [benchmark.py](benchmark.py) for the pinned import and [grading.py](grading.py) for scoring. Keep this split out of training.

```sh
grad benchmarks pull openfrontier/commonsense_qa
grad datasets import benchmark commonsense_qa
grad run commonsense_qa/benchmark.py --models qwen/qwen3.5-2b --limit 8 --plan
```

Replace `--plan` with `--wait` to run. Remove the limit for the full split.
