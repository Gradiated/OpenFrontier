<sub>2025 &nbsp; / &nbsp; REINFORCEMENT LEARNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# Adaptive Effort Control

What does using half as much effort mean on an easy question?

[![arXiv](https://img.shields.io/badge/arXiv-2510.27042-b31b1b)](https://arxiv.org/abs/2510.27042) · [e1: Learning Adaptive Control of Reasoning Effort](https://arxiv.org/abs/2510.27042)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Set the target as a fraction of the average response length for that question. A fractional budget can adapt even when a fixed token count cannot.

Use a target of 75 percent of the current group mean. No separate effort controller is trained.

| Run | [Settings](experiments.py) |
| --- | --- |
| centered | `enabled=False` |
| fraction | `enabled=True` |

Read the [training code](train.py) alongside the [starter environment](../../environments/math-reasoning/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py e1` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/e1 && cd e1
grad run train.py --plan
grad run train.py --check
grad run train.py
```

Use [gsm8k](../../benchmarks/gsm8k/) as a separate transfer check. Import it once per workspace and inspect the evaluation budget before running.

```sh
grad datasets import benchmark gsm8k
grad run benchmarks/gsm8k/benchmark.py --latest --limit 8 --plan
grad run benchmarks/gsm8k/benchmark.py --latest --limit 8 --wait
```
