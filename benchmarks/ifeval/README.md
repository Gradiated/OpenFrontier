# IFEVAL

[Source and revision](https://huggingface.co/datasets/google/IFEval/tree/966cd89545d6b6acfd7638bc708b98261ca58e84) · default · train

The score is the fraction of verifiable constraints satisfied per prompt, averaged over prompts. This differs from strict prompt-level accuracy. See [benchmark.py](benchmark.py) for the pinned import and [grading.py](grading.py) for scoring. Keep this split out of training.

```sh
grad benchmarks pull openfrontier/ifeval
grad datasets import benchmark ifeval
grad run ifeval/benchmark.py --models qwen/qwen3.5-2b --limit 8 --plan
```

Replace `--plan` with `--wait` to run. Remove the limit for the full split.
