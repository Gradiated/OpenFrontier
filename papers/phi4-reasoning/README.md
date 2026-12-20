<sub>2025 &nbsp; / &nbsp; REASONING &nbsp; / &nbsp; REDUCED STUDY</sub>

# Phi-4-reasoning

What changes when only the harder prompts carry long traces?

[![arXiv](https://img.shields.io/badge/arXiv-2504.21318-b31b1b)](https://arxiv.org/abs/2504.21318) · [Phi-4-reasoning Technical Report](https://arxiv.org/abs/2504.21318)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Long demonstrations cost more per example. Reserve explicit checks and alternative derivations for questions with larger intermediate products.

This isolates targeted reasoning supervision on a proxy difficulty split. It omits the teacher and reinforcement stages.

| Run | [Settings](experiments.py) |
| --- | --- |
| worked | `enabled=False` |
| targeted | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/worked-math/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py phi4-reasoning` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/phi4-reasoning && cd phi4-reasoning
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
