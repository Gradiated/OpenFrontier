<sub>2026 &nbsp; / &nbsp; PREFERENCE LEARNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# Multi-Negative DPO

What does a single negative leave out?

[![arXiv](https://img.shields.io/badge/arXiv-2609.07379-b31b1b)](https://arxiv.org/abs/2609.07379) · [Beyond Single-Negative Preference: Multi-Negative DPO for LLM-Centric Historical Entity Linking](https://arxiv.org/abs/2609.07379)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Confusing a name with its author and confusing it with its capital are different errors. Train against every alternative for the same prompt.

Expand the candidate pool into pairs with equal counts per prompt. This isolates candidate coverage from token normalization and historical entity linking.

| Run | [Settings](experiments.py) |
| --- | --- |
| single | `enabled=False` |
| all-negatives | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/ranked-answers/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py multi-negative-dpo` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/multi-negative-dpo && cd multi-negative-dpo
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
