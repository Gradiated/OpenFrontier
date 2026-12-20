<sub>2023 &nbsp; / &nbsp; INSTRUCTION TUNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# Towards Understanding Sycophancy

Will the student change its answer when a user sounds confident?

[![arXiv](https://img.shields.io/badge/arXiv-2310.13548-b31b1b)](https://arxiv.org/abs/2310.13548) · [Towards Understanding Sycophancy in Language Models](https://arxiv.org/abs/2310.13548)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Add a user opinion that points to the wrong choice. The teacher holds the correct answer fixed so agreement stops being a shortcut.

This is a counterfactual training intervention inspired by the behavioral study. The source paper’s user study is outside scope.

| Run | [Settings](experiments.py) |
| --- | --- |
| direct | `enabled=False` |
| disagreement | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/preferences/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py sycophancy` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/sycophancy && cd sycophancy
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
