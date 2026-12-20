# ARC EASY

[Source and revision](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453) · ARC-Easy · test

Score the generated answer letter against the correct option. This measures zero-shot generation accuracy. It can differ from likelihood-based or few-shot scores. See [benchmark.py](benchmark.py) for the pinned import and [grading.py](grading.py) for scoring. Keep this split out of training.

```sh
grad benchmarks pull openfrontier/arc_easy
grad datasets import benchmark arc_easy
grad run arc_easy/benchmark.py --models qwen/qwen3.5-2b --limit 8 --plan
```

Replace `--plan` with `--wait` to run. Remove the limit for the full split.
