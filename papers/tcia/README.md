<sub>2025 &nbsp; / &nbsp; INSTRUCTION TUNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# Task-centric instruction augmentation

Can you change the constraints while preserving the task?

[![arXiv](https://img.shields.io/badge/arXiv-2508.20374-b31b1b)](https://arxiv.org/abs/2508.20374) · [TCIA: A Task-Centric Instruction Augmentation Method for Instruction Finetuning](https://arxiv.org/abs/2508.20374)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Hold the query fixed. Combine it with a choice of two output constraints and construct the exact answer for each combination.

The small constraint space covers JSON and a labeled plain-text answer. It can be expanded without sampling a model.

| Run | [Settings](experiments.py) |
| --- | --- |
| direct | `enabled=False` |
| crossed | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/instructions/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py tcia` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/tcia && cd tcia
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
