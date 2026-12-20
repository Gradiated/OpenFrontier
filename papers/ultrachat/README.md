<sub>2023 &nbsp; / &nbsp; INSTRUCTION TUNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# UltraChat

Can a follow-up teach the model to use an earlier answer?

[![arXiv](https://img.shields.io/badge/arXiv-2305.14233-b31b1b)](https://arxiv.org/abs/2305.14233) · [Enhancing Chat Language Models by Scaling High-quality Instructional Conversations](https://arxiv.org/abs/2305.14233)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Ask for a value and then request the same value inside brackets. Compare a conversation with a self-contained request for the identical final text.

A scripted second turn stands in for simulated multi-turn chat. Only the last assistant reply contributes to loss.

| Run | [Settings](experiments.py) |
| --- | --- |
| single | `enabled=False` |
| dialogue | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/instructions/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py ultrachat` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/ultrachat && cd ultrachat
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
