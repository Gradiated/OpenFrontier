<sub>2024 &nbsp; / &nbsp; PREFERENCE LEARNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# sDPO

What if the policy sees only half of the comparisons at a time?

[![arXiv](https://img.shields.io/badge/arXiv-2403.19270-b31b1b)](https://arxiv.org/abs/2403.19270) · [sDPO: Don't Use Your Data All at Once](https://arxiv.org/abs/2403.19270)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Separate the data into two disjoint pools. Spend the first half of the updates on one pool and switch to the second for the rest.

This isolates staged presentation. Both arms keep a single frozen reference and optimizer, so it leaves reference refresh for a separate experiment.

| Run | [Settings](experiments.py) |
| --- | --- |
| all | `enabled=False` |
| staged | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/preferences/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py sequential-dpo` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/sequential-dpo && cd sequential-dpo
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
