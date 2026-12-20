<sub>2024 &nbsp; / &nbsp; INSTRUCTION TUNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# Llama 3 · rejection sampling

Does a judge pick better targets than a random draw?

[![arXiv](https://img.shields.io/badge/arXiv-2407.21783-b31b1b)](https://arxiv.org/abs/2407.21783) · [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Draw from the same pool of candidates. Train on one random reply or the highest scoring reply for each question.

The candidate pool and rewards are synthetic. This tests selection for supervised fine-tuning, one stage of Llama 3 post-training.

| Run | [Settings](experiments.py) |
| --- | --- |
| random | `enabled=False` |
| best | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/ranked-answers/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py llama-3` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/llama-3 && cd llama-3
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
