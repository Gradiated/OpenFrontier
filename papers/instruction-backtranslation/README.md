<sub>2023 &nbsp; / &nbsp; DATA GENERATION &nbsp; / &nbsp; REDUCED STUDY</sub>

# Instruction backtranslation

What question would make this paragraph a good answer?

[![arXiv](https://img.shields.io/badge/arXiv-2308.06259-b31b1b)](https://arxiv.org/abs/2308.06259) · [Self-Alignment with Instruction Backtranslation](https://arxiv.org/abs/2308.06259)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Start from a text worth imitating. Generate a plausible request for it, then use that request as the student prompt.

A single student proposes instructions for short summaries. Inspect them before scaling up. This omits the paper’s iterative quality filter.

| Run | [Settings](experiments.py) |
| --- | --- |
| original | `enabled=False` |
| backtranslate | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/summaries/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py instruction-backtranslation` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/instruction-backtranslation && cd instruction-backtranslation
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
