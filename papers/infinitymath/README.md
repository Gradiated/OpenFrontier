<sub>2024 &nbsp; / &nbsp; REASONING &nbsp; / &nbsp; REDUCED STUDY</sub>

# InfinityMATH

Can one worked example teach a whole family of calculations?

[![arXiv](https://img.shields.io/badge/arXiv-2408.07089-b31b1b)](https://arxiv.org/abs/2408.07089) · [InfinityMATH: A Scalable Instruction Tuning Dataset in Programmatic Mathematical Reasoning](https://arxiv.org/abs/2408.07089)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Separate the changing numbers from the invariant relationship, then train on a function and several substitutions.

This generates symbolic templates for one arithmetic family. Generalization to other operators requires more templates.

| Run | [Settings](experiments.py) |
| --- | --- |
| worked | `enabled=False` |
| parameterized | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/worked-math/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py infinitymath` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad papers fork infinitymath
cd infinitymath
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
