<sub>2026 &nbsp; / &nbsp; REINFORCEMENT LEARNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# Back to Basics in RL Exploration

How much should we reinforce an answer the policy already expects?

[![arXiv](https://img.shields.io/badge/arXiv-2602.05281-b31b1b)](https://arxiv.org/abs/2602.05281) · [Back to Basics: Revisiting Exploration in Reinforcement Learning for LLM Reasoning via Generative Probabilities](https://arxiv.org/abs/2602.05281)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

An unlikely success can reveal a path the policy seldom visits. Lower the weight of high-confidence responses.

Only the response confidence term is tested here. Mean sampled log probability approximates confidence and prompt perplexity is held out.

| Run | [Settings](experiments.py) |
| --- | --- |
| centered | `enabled=False` |
| confidence | `enabled=True` |

Read the [training code](train.py) alongside the [starter environment](../../environments/math-reasoning/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py exploration-confidence` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/exploration-confidence && cd exploration-confidence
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
