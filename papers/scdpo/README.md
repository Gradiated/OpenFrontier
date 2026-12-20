<sub>2024 &nbsp; / &nbsp; PREFERENCE LEARNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# Step-Controlled DPO

Does the position of an error matter?

[![arXiv](https://img.shields.io/badge/arXiv-2407.00782-b31b1b)](https://arxiv.org/abs/2407.00782) · [Step-Controlled DPO: Leveraging Stepwise Error for Enhanced Mathematical Reasoning](https://arxiv.org/abs/2407.00782)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Use the same arithmetic problem twice. One wrong solution starts with a bad product. Another gets the product right and makes its first mistake later.

A deterministic arithmetic corruption replaces model-generated errors. Compare early errors with the recorded last-step mistakes.

| Run | [Settings](experiments.py) |
| --- | --- |
| late | `enabled=False` |
| early | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/worked-math/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py scdpo` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/scdpo && cd scdpo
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
