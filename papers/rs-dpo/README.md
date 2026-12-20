<sub>2024 &nbsp; / &nbsp; PREFERENCE LEARNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# RS-DPO

Which pairs are worth keeping after sampling?

[![arXiv](https://img.shields.io/badge/arXiv-2402.10038-b31b1b)](https://arxiv.org/abs/2402.10038) · [RS-DPO: A Hybrid Rejection Sampling and Direct Preference Optimization Method for Alignment of Large Language Models](https://arxiv.org/abs/2402.10038)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Rank several answers to each prompt by reward. Keep every pair with a sufficiently wide gap instead of relying on the two extremes alone.

The candidate pool is supplied with each record. This runs the pairing and preference training stages on frozen samples.

| Run | [Settings](experiments.py) |
| --- | --- |
| extremes | `enabled=False` |
| gap-filter | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/ranked-answers/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py rs-dpo` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/rs-dpo && cd rs-dpo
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
