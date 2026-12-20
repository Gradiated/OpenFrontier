<sub>2023 &nbsp; / &nbsp; AGENT TRAINING &nbsp; / &nbsp; REDUCED STUDY</sub>

# Textbooks Are All You Need

What does a debugging exercise add to a clean solution?

[![arXiv](https://img.shields.io/badge/arXiv-2306.11644-b31b1b)](https://arxiv.org/abs/2306.11644) · [Textbooks Are All You Need](https://arxiv.org/abs/2306.11644)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Turn a mistake into a short lesson. Pair a concrete counterexample with an explanation and a corrected function.

This isolates exercise fine-tuning with authored examples. It omits textbook pretraining.

| Run | [Settings](experiments.py) |
| --- | --- |
| direct | `enabled=False` |
| exercises | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/code-edits/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py phi-1` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/phi-1 && cd phi-1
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
