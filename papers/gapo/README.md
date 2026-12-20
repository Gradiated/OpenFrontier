<sub>2026 &nbsp; / &nbsp; REINFORCEMENT LEARNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# Group Adaptive Clipping

Should a rare success get a wider trust region?

[![arXiv](https://img.shields.io/badge/arXiv-2609.00444-b31b1b)](https://arxiv.org/abs/2609.00444) · [Group Adaptive Clipping Policy Optimization](https://arxiv.org/abs/2609.00444)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Under a fixed clip, a strong advantage can lose its gradient at the same ratio as a weak one. Scale the allowed distance by the magnitude of the advantage.

This uses a bounded linear width. Two updates share a rollout batch so the second can actually encounter clipping.

| Run | [Settings](experiments.py) |
| --- | --- |
| baseline | `enabled=False` |
| adaptive | `enabled=True` |

Read the [training code](train.py) alongside the [starter environment](../../environments/math-reasoning/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py gapo` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/gapo && cd gapo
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
