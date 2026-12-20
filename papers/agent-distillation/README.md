<sub>2025 &nbsp; / &nbsp; AGENT TRAINING &nbsp; / &nbsp; REDUCED STUDY</sub>

# Distilling retrieval agents

Does giving the student a first thought help it choose a useful query?

[![arXiv](https://img.shields.io/badge/arXiv-2505.17612-b31b1b)](https://arxiv.org/abs/2505.17612) · [Distilling LLM Agent into Small Models with Retrieval and Code Tools](https://arxiv.org/abs/2505.17612)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Supervise the same search and answer twice, once from the bare question and once with a short plan in the prompt.

This isolates first-thought conditioning on recorded retrieval traces. Code execution and teacher search are outside the comparison.

| Run | [Settings](experiments.py) |
| --- | --- |
| query | `enabled=False` |
| plan | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/search/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py agent-distillation` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/agent-distillation && cd agent-distillation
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
