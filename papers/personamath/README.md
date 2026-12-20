<sub>2024 &nbsp; / &nbsp; REASONING &nbsp; / &nbsp; REDUCED STUDY</sub>

# PersonaMath

Can the same reasoning be taught through different roles?

[![arXiv](https://img.shields.io/badge/arXiv-2410.01504-b31b1b)](https://arxiv.org/abs/2410.01504) · [PersonaMath: Enhancing Math Reasoning through Persona-Driven Data Augmentation](https://arxiv.org/abs/2410.01504)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

An inventory clerk checks the stock balance. A tutor explains the operation. Both must end with the same number.

Two authored roles and a fixed check stand in for large-scale persona generation.

| Run | [Settings](experiments.py) |
| --- | --- |
| worked | `enabled=False` |
| roles | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/worked-math/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py personamath` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/personamath && cd personamath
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
