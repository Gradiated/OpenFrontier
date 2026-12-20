<sub>2023 &nbsp; / &nbsp; PREFERENCE LEARNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# RSO

When has a preference pair taught us enough?

[![arXiv](https://img.shields.io/badge/arXiv-2309.06657-b31b1b)](https://arxiv.org/abs/2309.06657) · [Statistical Rejection Sampling Improves Preference Optimization](https://arxiv.org/abs/2309.06657)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Logistic loss keeps pushing on a pair even after the winner is well ahead. A hinge stops at a specified gap.

This isolates the hinge objective on fixed pairs. It omits rejection sampling from a learned reward model.

| Run | [Settings](experiments.py) |
| --- | --- |
| dpo | `enabled=False` |
| hinge | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/preferences/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py rso` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/rso && cd rso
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
