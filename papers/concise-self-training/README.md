<sub>2025 &nbsp; / &nbsp; REINFORCEMENT LEARNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# Concise Self-Training

Which of the model’s own solutions should it imitate?

[![arXiv](https://img.shields.io/badge/arXiv-2502.20122-b31b1b)](https://arxiv.org/abs/2502.20122) · [Self-Training Elicits Concise Reasoning in Large Language Models](https://arxiv.org/abs/2502.20122)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

From a set of correct attempts choose the shortest. Compare with choosing the first correct attempt, keeping the number of demonstrations fixed.

This isolates best-of-N self-training. The few-shot compression prompts are omitted.

| Run | [Settings](experiments.py) |
| --- | --- |
| first | `enabled=False` |
| shortest | `enabled=True` |

Read the [training code](train.py) alongside the [starter environment](../../environments/math-reasoning/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py concise-self-training` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/concise-self-training && cd concise-self-training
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
