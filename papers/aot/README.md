<sub>2024 &nbsp; / &nbsp; PREFERENCE LEARNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# Distributional Preference Alignment

Do the weakest winners still beat the weakest losers?

[![arXiv](https://img.shields.io/badge/arXiv-2406.05882-b31b1b)](https://arxiv.org/abs/2406.05882) · [Distributional Preference Alignment of LLMs via Optimal Transport](https://arxiv.org/abs/2406.05882)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Sort the chosen and rejected log ratios independently. Matching the two ordered lists compares corresponding quantiles instead of individual annotated pairs.

This is the unpaired optimal transport objective. A batch of four has very coarse quantiles.

| Run | [Settings](experiments.py) |
| --- | --- |
| dpo | `enabled=False` |
| quantiles | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/preferences/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py aot` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/aot && cd aot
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
