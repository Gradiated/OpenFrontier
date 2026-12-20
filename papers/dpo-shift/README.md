<sub>2025 &nbsp; / &nbsp; PREFERENCE LEARNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# DPO-Shift

What changes if the loser has less leverage?

[![arXiv](https://img.shields.io/badge/arXiv-2502.07599-b31b1b)](https://arxiv.org/abs/2502.07599) · [DPO-Shift: Shifting the Distribution of Direct Preference Optimization](https://arxiv.org/abs/2502.07599)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

The same margin can come from increasing the winner or decreasing the loser. Discount the rejected log ratio and watch both terms separately.

This uses a constant shift factor of 0.8. Track chosen likelihood alongside accuracy.

| Run | [Settings](experiments.py) |
| --- | --- |
| dpo | `enabled=False` |
| shift | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/preferences/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py dpo-shift` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/dpo-shift && cd dpo-shift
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
