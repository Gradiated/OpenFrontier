<sub>2025 &nbsp; / &nbsp; INSTRUCTION TUNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# Large-scale data selection

Does filtering help as you increase the fraction you keep?

[![arXiv](https://img.shields.io/badge/arXiv-2503.01807-b31b1b)](https://arxiv.org/abs/2503.01807) · [Large-Scale Data Selection for Instruction Tuning](https://arxiv.org/abs/2503.01807)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Keep the top examples by quality or take a random sample. Change the retained fraction in both arms to see when the rankings stop mattering.

Scores are authored for this small pool. A half-size sample is the starting point for the sweep.

| Run | [Settings](experiments.py) |
| --- | --- |
| random | `enabled=False` |
| quality | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/preferences/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py selection-at-scale` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/selection-at-scale && cd selection-at-scale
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
