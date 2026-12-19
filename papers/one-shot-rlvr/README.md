<sub>2025 &nbsp; / &nbsp; REINFORCEMENT LEARNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# One-Shot RLVR

How much can one question teach?

[![arXiv](https://img.shields.io/badge/arXiv-2504.20571-b31b1b)](https://arxiv.org/abs/2504.20571) · [Reinforcement Learning for Reasoning in Large Language Models with One Training Example](https://arxiv.org/abs/2504.20571)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Keep the optimizer budget and sample count per question fixed. Reuse one question for every batch and inspect transfer to unseen problems.

The single example is the first after the seeded shuffle. Compare several seeds before drawing conclusions.

| Run | [Settings](experiments.py) |
| --- | --- |
| baseline | `enabled=False` |
| one-question | `enabled=True` |

Read the [training code](train.py) alongside the [starter environment](../../environments/math-reasoning/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py one-shot-rlvr` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad papers fork one-shot-rlvr
cd one-shot-rlvr
grad train --plan
grad papers check
grad train
```

Use [gsm8k](../../benchmarks/gsm8k/) as a separate transfer check. Import it once per workspace and inspect the evaluation budget before running.

```sh
grad datasets import benchmark gsm8k
grad eval --latest --limit 8 --plan
grad eval --latest --limit 8 --wait
```
