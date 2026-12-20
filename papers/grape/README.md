<sub>2025 &nbsp; / &nbsp; DISTILLATION &nbsp; / &nbsp; REDUCED STUDY</sub>

# GRAPE

What if the student picks which teacher answer to imitate?

[![arXiv](https://img.shields.io/badge/arXiv-2502.04194-b31b1b)](https://arxiv.org/abs/2502.04194) · [The Best Instruction-Tuning Data are Those That Fit](https://arxiv.org/abs/2502.04194)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Score candidate answers under the initial student. Compare its most likely answer for each question with the one a judge prefers.

Only the leading three candidates enter the pool. Scores are mean token log probabilities. Replace the synthetic pool with verified teacher samples.

| Run | [Settings](experiments.py) |
| --- | --- |
| reward | `enabled=False` |
| likelihood | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/ranked-answers/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py grape` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/grape && cd grape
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
