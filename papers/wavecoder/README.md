<sub>2023 &nbsp; / &nbsp; AGENT TRAINING &nbsp; / &nbsp; REDUCED STUDY</sub>

# WaveCoder

What can a model learn from a function besides how to write it?

[![arXiv](https://img.shields.io/badge/arXiv-2312.14187-b31b1b)](https://arxiv.org/abs/2312.14187) · [WaveCoder: Widespread And Versatile Enhanced Instruction Tuning with Refined Data Generation](https://arxiv.org/abs/2312.14187)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

One implementation gives us four tasks. Write it, describe it, translate it and repair a broken version. Compare that mixture with generation alone.

The same four snippets supply all tasks. This tests instruction diversity at fixed optimizer steps with different token counts.

| Run | [Settings](experiments.py) |
| --- | --- |
| direct | `enabled=False` |
| four-tasks | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/code-edits/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py wavecoder` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/wavecoder && cd wavecoder
grad run train.py --plan
grad run train.py --check
grad run train.py
```

Use [repair-suite](../../benchmarks/repair-suite/) as a transfer check. Review the Dockerfiles and tests before running. The agent uses local Docker and a separately billed sampler. Task instructions and evaluation outputs go to your workspace.

~~~sh
grad envs verify benchmarks/repair-suite/tasks
grad run benchmarks/repair-suite/benchmark.py --latest --limit 2 --plan
grad run benchmarks/repair-suite/benchmark.py --latest --limit 2 --wait
~~~
