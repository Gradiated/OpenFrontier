<sub>2024 &nbsp; / &nbsp; PREFERENCE LEARNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# Length-Regularized DPO

Should a longer answer have to justify each additional token?

[![arXiv](https://img.shields.io/badge/arXiv-2406.11817-b31b1b)](https://arxiv.org/abs/2406.11817) · [Iterative Length-Regularized Direct Preference Optimization: A Case Study on Improving 7B Language Models to GPT-4 Level](https://arxiv.org/abs/2406.11817)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Rewarding elaborate winners can teach verbosity. Add the known length contribution to the implicit reward gap so preference learning can discount that contribution.

One fixed-pair round isolates length regularization. Here lengths are counted from the completion mask.

| Run | [Settings](experiments.py) |
| --- | --- |
| dpo | `enabled=False` |
| length | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/summaries/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py ilr-dpo` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/ilr-dpo && cd ilr-dpo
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
