<sub>2023 &nbsp; / &nbsp; INSTRUCTION TUNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# Llama 2 · Ghost Attention

How do you teach a model to remember a style request two turns later?

[![arXiv](https://img.shields.io/badge/arXiv-2307.09288-b31b1b)](https://arxiv.org/abs/2307.09288) · [Llama 2: Open Foundation and Fine-Tuned Chat Models](https://arxiv.org/abs/2307.09288)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Use a persistent style rule on the first turn. Silently repeat it on later user turns in one training arm. Only supervise the last response.

This isolates the instruction repetition and masking pattern with a bracket rule. It omits the rest of the Llama 2 alignment pipeline.

| Run | [Settings](experiments.py) |
| --- | --- |
| first-turn | `enabled=False` |
| repeat | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/instructions/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py llama-2` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/llama-2 && cd llama-2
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
