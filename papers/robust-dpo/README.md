<sub>2024 &nbsp; / &nbsp; PREFERENCE LEARNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# Robust DPO

What if one preference in ten is backwards?

[![arXiv](https://img.shields.io/badge/arXiv-2403.00409-b31b1b)](https://arxiv.org/abs/2403.00409) · [Provably Robust DPO: Aligning Language Models with Noisy Feedback](https://arxiv.org/abs/2403.00409)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

An observed loss mixes correct and flipped labels. Subtract the flipped contribution and rescale to estimate the clean loss.

Assume independent flips at a known rate. The tiny records do not estimate the noise rate for you.

| Run | [Settings](experiments.py) |
| --- | --- |
| dpo | `enabled=False` |
| debiased | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/preferences/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py robust-dpo` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad papers fork robust-dpo
cd robust-dpo
grad train --plan
grad papers check
grad train
```

Use [ifeval](../../benchmarks/ifeval/) as a separate transfer check. Import it once per workspace and inspect the evaluation budget before running.

```sh
grad datasets import benchmark ifeval
grad eval --latest --limit 8 --plan
grad eval --latest --limit 8 --wait
```
