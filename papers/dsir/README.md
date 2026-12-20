<sub>2023 &nbsp; / &nbsp; INSTRUCTION TUNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# Data selection via importance resampling

Can word counts steer a training set toward a downstream task?

[![arXiv](https://img.shields.io/badge/arXiv-2302.03169-b31b1b)](https://arxiv.org/abs/2302.03169) · [Data Selection for Language Models via Importance Resampling](https://arxiv.org/abs/2302.03169)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Estimate how much more likely each request is under a target corpus than the source pool. Use those ratios to sample without replacement.

A smoothed unigram model replaces hashed n-grams. A fixed seed couples the uniform and weighted draws.

| Run | [Settings](experiments.py) |
| --- | --- |
| uniform | `enabled=False` |
| resample | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/preferences/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py dsir` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/dsir && cd dsir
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
