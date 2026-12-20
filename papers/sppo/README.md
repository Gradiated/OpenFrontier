<sub>2024 &nbsp; / &nbsp; PREFERENCE LEARNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# Self-Play Preference Optimization

How far should each side of a pair move?

[![arXiv](https://img.shields.io/badge/arXiv-2405.00675-b31b1b)](https://arxiv.org/abs/2405.00675) · [Self-Play Preference Optimization for Language Model Alignment](https://arxiv.org/abs/2405.00675)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

In the hard-label version the winner and loser have opposite targets. Overshooting a target costs just as undershooting it does.

This fits one round of SPPO-hard on recorded outcomes. Self-play collection and later reference refreshes are outside the comparison.

| Run | [Settings](experiments.py) |
| --- | --- |
| dpo | `enabled=False` |
| hard-targets | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/preferences/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py sppo` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/sppo && cd sppo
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
