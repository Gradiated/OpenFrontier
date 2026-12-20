<sub>2026 &nbsp; / &nbsp; REINFORCEMENT LEARNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# Memory-Enhanced Reward Shaping

Should a repeated mistake receive the same feedback twice?

[![arXiv](https://img.shields.io/badge/arXiv-2604.11297-b31b1b)](https://arxiv.org/abs/2604.11297) · [The Past Is Not Past: Memory-Enhanced Dynamic Reward Shaping](https://arxiv.org/abs/2604.11297)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Store bad attempts by question. When the same answer returns, subtract a small penalty and compare the diversity of the next batch.

The memory uses exact strings in place of clustered hidden states. It persists across batches within a run.

| Run | [Settings](experiments.py) |
| --- | --- |
| fixed | `enabled=False` |
| remember | `enabled=True` |

Read the [training code](train.py) alongside the [starter environment](../../environments/math-reasoning/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py meds` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/meds && cd meds
grad run train.py --plan
grad run train.py --check
grad run train.py
```

Use [gsm8k](../../benchmarks/gsm8k/) as a separate transfer check. Import it once per workspace and inspect the evaluation budget before running.

```sh
grad datasets import benchmark gsm8k
grad run benchmarks/gsm8k/benchmark.py --latest --limit 8 --plan
grad run benchmarks/gsm8k/benchmark.py --latest --limit 8 --wait
```
