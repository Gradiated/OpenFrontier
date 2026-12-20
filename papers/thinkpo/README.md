<sub>2025 &nbsp; / &nbsp; PREFERENCE LEARNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# ThinkPO

Can a short correct answer be a negative example?

[![arXiv](https://img.shields.io/badge/arXiv-2502.13173-b31b1b)](https://arxiv.org/abs/2502.13173) · [Thinking Preference Optimization](https://arxiv.org/abs/2502.13173)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Prefer a worked solution over a correct shortcut. The arithmetic result stays fixed, so the preference signal concerns the explanation.

Use recorded short and long targets in one preference round. Inspect generated lengths as well as correctness.

| Run | [Settings](experiments.py) |
| --- | --- |
| prefer-answer | `enabled=False` |
| prefer-reasoning | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/worked-math/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py thinkpo` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/thinkpo && cd thinkpo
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
