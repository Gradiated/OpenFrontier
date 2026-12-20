<sub>2025 &nbsp; / &nbsp; REASONING &nbsp; / &nbsp; REDUCED STUDY</sub>

# Critique Fine-Tuning

Can a student learn more by grading a solution than by copying it?

[![arXiv](https://img.shields.io/badge/arXiv-2501.17703-b31b1b)](https://arxiv.org/abs/2501.17703) · [Critique Fine-Tuning: Learning to Critique is More Effective than Learning to Imitate](https://arxiv.org/abs/2501.17703)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Ask the student to diagnose the wrong operation and justify the correction. The target starts with the fault.

The critiques use a deterministic error template for the single error family in this data.

| Run | [Settings](experiments.py) |
| --- | --- |
| worked | `enabled=False` |
| critique | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/worked-math/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py critique-finetuning` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/critique-finetuning && cd critique-finetuning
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
