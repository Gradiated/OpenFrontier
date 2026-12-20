<sub>2024 &nbsp; / &nbsp; DISTILLATION &nbsp; / &nbsp; REDUCED STUDY</sub>

# Stronger Models Are Not Stronger Teachers

Does the same teacher suit every base model?

[![arXiv](https://img.shields.io/badge/arXiv-2411.07133-b31b1b)](https://arxiv.org/abs/2411.07133) · [Stronger Models are NOT Stronger Teachers for Instruction Tuning](https://arxiv.org/abs/2411.07133)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Choose one teacher across the whole pool. Trade off the teacher’s average reward against how likely the student finds its answers.

Candidate positions stand in for teachers. This probes compatibility with an additive likelihood bonus, a simplified alternative to the paper’s CAR metric.

| Run | [Settings](experiments.py) |
| --- | --- |
| reward | `enabled=False` |
| compatible | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/ranked-answers/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py teacher-compatibility` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/teacher-compatibility && cd teacher-compatibility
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
