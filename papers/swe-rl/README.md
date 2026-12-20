<sub>2025 &nbsp; / &nbsp; REINFORCEMENT LEARNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# SWE-RL

How much credit should a nearly correct patch earn?

[![arXiv](https://img.shields.io/badge/arXiv-2502.18449-b31b1b)](https://arxiv.org/abs/2502.18449) · [SWE-RL: Advancing LLM Reasoning via Reinforcement Learning on Open Software Evolution](https://arxiv.org/abs/2502.18449)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

A program can differ from a recorded solution by one character or by every line. Use edit similarity as a dense signal and compare it with exact matching.

The tasks are short Python edits. Textual similarity does not establish that a patch works. Evaluate executable repairs separately.

| Run | [Settings](experiments.py) |
| --- | --- |
| exact | `enabled=False` |
| similarity | `enabled=True` |

Read the [training code](train.py) alongside the [starter environment](../../environments/code-edits/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py swe-rl` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/swe-rl && cd swe-rl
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
