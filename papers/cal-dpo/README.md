<sub>2024 &nbsp; / &nbsp; PREFERENCE LEARNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# Cal-DPO

Would the model assign the same score to two equally good answers?

[![arXiv](https://img.shields.io/badge/arXiv-2412.14516-b31b1b)](https://arxiv.org/abs/2412.14516) · [Cal-DPO: Calibrated Direct Preference Optimization for Language Model Alignment](https://arxiv.org/abs/2412.14516)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

A pairwise gap says nothing about where the two scores sit. Squared penalties pull a winning and losing log ratio toward opposite anchors.

This isolates the calibration term added to the pair loss. It uses a fixed reference throughout.

| Run | [Settings](experiments.py) |
| --- | --- |
| dpo | `enabled=False` |
| calibrated | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/preferences/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py cal-dpo` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/cal-dpo && cd cal-dpo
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
