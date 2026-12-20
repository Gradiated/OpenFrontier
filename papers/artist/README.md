<sub>2025 &nbsp; / &nbsp; REINFORCEMENT LEARNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# ARTIST

Can a calculator call learn from the final answer alone?

[![arXiv](https://img.shields.io/badge/arXiv-2505.01441-b31b1b)](https://arxiv.org/abs/2505.01441) · [Agentic Reasoning and Tool Integration for LLMs via Reinforcement Learning](https://arxiv.org/abs/2505.01441)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

A successful second turn can reward the expression written on the first turn. Remove first-turn credit while keeping the observations and final reward identical.

The tool is an arithmetic evaluator. This tests where credit lands in two-turn episodes rather than training a general tool router.

| Run | [Settings](experiments.py) |
| --- | --- |
| last | `enabled=False` |
| all-turns | `enabled=True` |

Read the [training code](train.py) alongside the [starter environment](../../environments/arithmetic-tool/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py artist` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/artist && cd artist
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
