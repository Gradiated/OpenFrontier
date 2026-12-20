<sub>2024 &nbsp; / &nbsp; AGENT TRAINING &nbsp; / &nbsp; REDUCED STUDY</sub>

# Seal-Tools

How does an agent learn the boundary between a question and a tool argument?

[![arXiv](https://img.shields.io/badge/arXiv-2405.08355-b31b1b)](https://arxiv.org/abs/2405.08355) · [Seal-Tools: Self-Instruct Tool Learning Dataset for Agent Tuning and Detailed Benchmark](https://arxiv.org/abs/2405.08355)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Write down the search interface. Train the exact function name and arguments, then the answer conditioned on its return value.

This uses a single synthetic search API with recorded results. The calls are JSON targets and the held-out benchmark uses bash.

| Run | [Settings](experiments.py) |
| --- | --- |
| direct | `enabled=False` |
| tool-use | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/search/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py seal-tools` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/seal-tools && cd seal-tools
grad run train.py --plan
grad run train.py --check
grad run train.py
```

Use [two-hop](../../benchmarks/two-hop/) as a transfer check. Review the Dockerfiles and tests before running. The agent uses local Docker and a separately billed sampler. Task instructions and evaluation outputs go to your workspace.

~~~sh
grad envs verify benchmarks/two-hop/tasks
grad run benchmarks/two-hop/benchmark.py --latest --limit 2 --plan
grad run benchmarks/two-hop/benchmark.py --latest --limit 2 --wait
~~~
