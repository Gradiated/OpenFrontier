<sub>2026 &nbsp; / &nbsp; REINFORCEMENT LEARNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# Search-P1

Can an unsuccessful search still make a useful first move?

[![arXiv](https://img.shields.io/badge/arXiv-2602.22576-b31b1b)](https://arxiv.org/abs/2602.22576) · [Search-P1: Path-Centric Reward Shaping for Stable and Efficient Agentic RAG Training](https://arxiv.org/abs/2602.22576)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

The final answer is only one part of a search trajectory. Score the first query against the evidence it was supposed to find.

A known query replaces the reference planner. This measures lexical overlap and final correctness on a four-document corpus.

| Run | [Settings](experiments.py) |
| --- | --- |
| centered | `enabled=False` |
| path | `enabled=True` |

Read the [training code](train.py) alongside the [starter environment](../../environments/search/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py search-p1` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/search-p1 && cd search-p1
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
