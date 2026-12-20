<sub>2024 &nbsp; / &nbsp; DATA GENERATION &nbsp; / &nbsp; REDUCED STUDY</sub>

# GLAN

Can a syllabus produce more varied questions than a single example?

[![arXiv](https://img.shields.io/badge/arXiv-2402.13064-b31b1b)](https://arxiv.org/abs/2402.13064) · [Synthetic Data (Almost) from Scratch: Generalized Instruction Tuning for Language Models](https://arxiv.org/abs/2402.13064)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Select a discipline from a short taxonomy. Generate an exercise for that discipline and ask the same model for a solution.

The taxonomy has one level of skills. The baseline uses example-driven generation with the same number of samples.

| Run | [Settings](experiments.py) |
| --- | --- |
| example | `enabled=False` |
| taxonomy | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/instructions/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py glan` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/glan && cd glan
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
