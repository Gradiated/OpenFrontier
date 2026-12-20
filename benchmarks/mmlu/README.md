# MMLU

[Source and revision](https://huggingface.co/datasets/cais/mmlu/tree/c30699e8356da336a370243923dbaf21066bb9fe) · all · test

Score the generated answer letter against the correct option. This measures zero-shot generation accuracy. It can differ from likelihood-based or few-shot scores. See [benchmark.py](benchmark.py) for the pinned import and [grading.py](grading.py) for scoring. Keep this split out of training.

```sh
grad benchmarks pull openfrontier/mmlu
grad datasets import benchmark mmlu
grad run mmlu/benchmark.py --models qwen/qwen3.5-2b --limit 8 --plan
```

Replace `--plan` with `--wait` to run. Remove the limit for the full split.
