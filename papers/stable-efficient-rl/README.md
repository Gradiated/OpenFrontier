<sub>2025 &nbsp; / &nbsp; REINFORCEMENT LEARNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# Stable RL for Efficient Reasoning

When is it safe to reward brevity?

[![arXiv](https://img.shields.io/badge/arXiv-2505.18086-b31b1b)](https://arxiv.org/abs/2505.18086) · [Stable Reinforcement Learning for Efficient Reasoning](https://arxiv.org/abs/2505.18086)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

A model that solves one problem in ten may still need room to explore. Wait until at least half the attempts succeed before discounting long answers.

Gate a linear length penalty by the observed group success rate. Try a higher threshold on hard questions.

| Run | [Settings](experiments.py) |
| --- | --- |
| centered | `enabled=False` |
| gated | `enabled=True` |

Read the [training code](train.py) alongside the [starter environment](../../environments/math-reasoning/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py stable-efficient-rl` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/stable-efficient-rl && cd stable-efficient-rl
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
