<sub>2024 &nbsp; / &nbsp; INSTRUCTION TUNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# Rethinking data selection at scale

Can sorting by length beat a random sample?

[![arXiv](https://img.shields.io/badge/arXiv-2410.09335-b31b1b)](https://arxiv.org/abs/2410.09335) · [Rethinking Data Selection at Scale: Random Selection is Almost All You Need](https://arxiv.org/abs/2410.09335)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Keep the same number of examples and optimizer steps. Compare a seeded sample with the longest prompt and answer pairs.

Length is measured in words here. A meaningful comparison at scale needs repeated draws and a token-matched control.

| Run | [Settings](experiments.py) |
| --- | --- |
| random | `enabled=False` |
| longest | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/preferences/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py random-selection` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/random-selection && cd random-selection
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
