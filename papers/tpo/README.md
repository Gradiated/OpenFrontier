<sub>2024 &nbsp; / &nbsp; PREFERENCE LEARNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# Triple Preference Optimization

What can an expert target add to a ranking?

[![arXiv](https://img.shields.io/badge/arXiv-2405.16681-b31b1b)](https://arxiv.org/abs/2405.16681) · [Triple Preference Optimization: Achieving Better Alignment with Less Data in a Single Step Optimization](https://arxiv.org/abs/2405.16681)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Imitate an expert calculation while ranking a short answer above a mistaken calculation for the same question. The expert target need never appear in the ranked pair.

The three responses come from recorded arithmetic examples. Compare this joint update to a reference-free pair update.

| Run | [Settings](experiments.py) |
| --- | --- |
| pair | `enabled=False` |
| triple | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/worked-math/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py tpo` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/tpo && cd tpo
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
