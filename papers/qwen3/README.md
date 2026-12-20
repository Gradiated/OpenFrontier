<sub>2025 &nbsp; / &nbsp; REASONING &nbsp; / &nbsp; REDUCED STUDY</sub>

# Qwen3

Can one model switch between a short answer and a worked solution?

[![arXiv](https://img.shields.io/badge/arXiv-2505.09388-b31b1b)](https://arxiv.org/abs/2505.09388) · [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Give the exact same question two different control instructions. A context tag tells the policy when to spend tokens on a derivation.

This isolates supervised thinking-mode fusion. The strings are explicit training cues and do not change the serving template.

| Run | [Settings](experiments.py) |
| --- | --- |
| worked | `enabled=False` |
| two-modes | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/worked-math/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py qwen3` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/qwen3 && cd qwen3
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
