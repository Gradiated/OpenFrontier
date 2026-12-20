<sub>2024 &nbsp; / &nbsp; REASONING &nbsp; / &nbsp; REDUCED STUDY</sub>

# DeepSeek-V3

How much reasoning should survive distillation?

[![arXiv](https://img.shields.io/badge/arXiv-2412.19437-b31b1b)](https://arxiv.org/abs/2412.19437) · [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Keep the calculation but change the amount of visible explanation. A short derivation can preserve the crucial operation while removing narration.

This probes style control during reasoning distillation. The traces are supplied locally and the architecture is unchanged.

| Run | [Settings](experiments.py) |
| --- | --- |
| worked | `enabled=False` |
| style-control | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/worked-math/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py deepseek-v3` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/deepseek-v3 && cd deepseek-v3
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
