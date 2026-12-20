<sub>2025 &nbsp; / &nbsp; PREFERENCE LEARNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# Gamma-PO

Should every pair aim for the same gap?

[![arXiv](https://img.shields.io/badge/arXiv-2506.03690-b31b1b)](https://arxiv.org/abs/2506.03690) · [Robust Preference Optimization via Dynamic Target Margins](https://arxiv.org/abs/2506.03690)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

A near tie and a clear win carry different evidence. Set the target margin from the confidence recorded alongside each pair.

The example uses a linear map of the supplied one-to-five scores as a margin proxy. It omits fitting a reward model.

| Run | [Settings](experiments.py) |
| --- | --- |
| dpo | `enabled=False` |
| adaptive | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/preferences/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py gamma-po` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/gamma-po && cd gamma-po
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
