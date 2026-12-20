<sub>2023 &nbsp; / &nbsp; PREFERENCE LEARNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# Multi-Objective DPO

How much helpfulness should a privacy gain cost?

[![arXiv](https://img.shields.io/badge/arXiv-2310.03708-b31b1b)](https://arxiv.org/abs/2310.03708) · [Beyond One-Preference-Fits-All Alignment: Multi-Objective Direct Preference Optimization](https://arxiv.org/abs/2310.03708)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

If a second reward already explains a preference, the learned policy needs less incentive from the main comparison. Subtract the fixed helpfulness gap from the learned margin.

Privacy is the primary objective. The first element of each score vector stands in for a frozen helpfulness model.

| Run | [Settings](experiments.py) |
| --- | --- |
| dpo | `enabled=False` |
| two-rewards | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/feedback/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py modpo` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/modpo && cd modpo
grad run train.py --plan
grad run train.py --check
grad run train.py
```

Use [truthfulqa_mc1](../../benchmarks/truthfulqa_mc1/) as a separate transfer check. Import it once per workspace and inspect the evaluation budget before running.

```sh
grad datasets import benchmark truthfulqa_mc1
grad run benchmarks/truthfulqa_mc1/benchmark.py --latest --limit 8 --plan
grad run benchmarks/truthfulqa_mc1/benchmark.py --latest --limit 8 --wait
```
