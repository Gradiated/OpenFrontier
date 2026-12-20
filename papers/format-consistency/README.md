<sub>2023 &nbsp; / &nbsp; INSTRUCTION TUNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# Format consistency

How much does a consistent prompt wrapper matter?

[![arXiv](https://img.shields.io/badge/arXiv-2307.15504-b31b1b)](https://arxiv.org/abs/2307.15504) · [Exploring Format Consistency for Instruction Tuning](https://arxiv.org/abs/2307.15504)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Use the same tasks and targets. Compare one template with two templates that alternate by example.

This isolates input formatting while keeping answer strings identical.

| Run | [Settings](experiments.py) |
| --- | --- |
| mixed | `enabled=False` |
| consistent | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/instructions/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py format-consistency` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/format-consistency && cd format-consistency
grad run train.py --plan
grad run train.py --check
grad run train.py
```

Use [ifeval](../../benchmarks/ifeval/) as a separate transfer check. Import it once per workspace and inspect the evaluation budget before running.

```sh
grad datasets import benchmark ifeval
grad run benchmarks/ifeval/benchmark.py --latest --limit 8 --plan
grad run benchmarks/ifeval/benchmark.py --latest --limit 8 --wait
```
