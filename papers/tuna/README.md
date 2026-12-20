<sub>2023 &nbsp; / &nbsp; PREFERENCE LEARNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# Tuna

Can feedback teach more than the winning response?

[![arXiv](https://img.shields.io/badge/arXiv-2310.13385-b31b1b)](https://arxiv.org/abs/2310.13385) · [Tuna: Instruction Tuning using Feedback from Large Language Models](https://arxiv.org/abs/2310.13385)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Turn a pair of teacher scores into a soft preference. Compare that probability with treating every win as certain.

This tests probabilistic ranking alone. The fixture supplies helpfulness and privacy scores and the model compares mean token log probabilities.

| Run | [Settings](experiments.py) |
| --- | --- |
| hard | `enabled=False` |
| soft | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/feedback/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py tuna` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/tuna && cd tuna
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
