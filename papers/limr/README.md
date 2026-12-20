<sub>2025 &nbsp; / &nbsp; REINFORCEMENT LEARNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# LIMR

Which questions are worth a second training pass?

[![arXiv](https://img.shields.io/badge/arXiv-2502.11886-b31b1b)](https://arxiv.org/abs/2502.11886) · [LIMR: Less is More for RL Scaling](https://arxiv.org/abs/2502.11886)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Take a pilot sample and keep questions on which the policy sometimes succeeds. A full batch of failures offers no relative signal.

This isolates subset selection with a one-pass mixed-outcome proxy for learnability. The pilot also costs tokens.

| Run | [Settings](experiments.py) |
| --- | --- |
| baseline | `enabled=False` |
| pilot | `enabled=True` |

Read the [training code](train.py) alongside the [starter environment](../../environments/math-reasoning/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py limr` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/limr && cd limr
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
