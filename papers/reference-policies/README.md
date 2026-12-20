<sub>2024 &nbsp; / &nbsp; PREFERENCE LEARNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# Understanding Reference Policies

What does a frozen reference contribute?

[![arXiv](https://img.shields.io/badge/arXiv-2407.13709-b31b1b)](https://arxiv.org/abs/2407.13709) · [Understanding Reference Policies in Direct Preference Optimization](https://arxiv.org/abs/2407.13709)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

If one answer is already much more likely at initialization, subtracting its starting advantage changes how much the pair teaches.

Hold the initialization fixed and drop the reference correction from the loss. This omits comparisons across model families.

| Run | [Settings](experiments.py) |
| --- | --- |
| dpo | `enabled=False` |
| no-reference | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/preferences/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py reference-policies` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/reference-policies && cd reference-policies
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
