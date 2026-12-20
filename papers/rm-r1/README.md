<sub>2025 &nbsp; / &nbsp; PREFERENCE LEARNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# RM-R1

How can we tell whether a judge prefers the first reply by default?

[![arXiv](https://img.shields.io/badge/arXiv-2505.02387-b31b1b)](https://arxiv.org/abs/2505.02387) · [RM-R1: Reward Modeling as Reasoning](https://arxiv.org/abs/2505.02387)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Present both orderings. A reasoning judge has to identify the privacy problem and pick the better answer each time.

The comparison covers supervised judge initialization. It omits the reinforcement stage and uses a small authored rubric.

| Run | [Settings](experiments.py) |
| --- | --- |
| choice | `enabled=False` |
| explain | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/feedback/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py rm-r1` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/rm-r1 && cd rm-r1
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
