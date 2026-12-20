<sub>2025 &nbsp; / &nbsp; REINFORCEMENT LEARNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# GRPO-LEAD

Which problems should receive the strongest pressure to shorten answers?

[![arXiv](https://img.shields.io/badge/arXiv-2504.09696-b31b1b)](https://arxiv.org/abs/2504.09696) · [GRPO-LEAD: A Difficulty-Aware Reinforcement Learning Approach for Concise Mathematical Reasoning in Language Models](https://arxiv.org/abs/2504.09696)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

A rare correct completion is precious. Discount length more on easy questions, penalize hitting the cap, then amplify the harder groups.

This small difficulty ablation uses the success fraction and completion limit as proxies. It omits response-level error annotation.

| Run | [Settings](experiments.py) |
| --- | --- |
| centered | `enabled=False` |
| difficulty | `enabled=True` |

Read the [training code](train.py) alongside the [starter environment](../../environments/math-reasoning/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py grpo-lead` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/grpo-lead && cd grpo-lead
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
