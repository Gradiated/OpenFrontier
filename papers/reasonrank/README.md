<sub>2025 &nbsp; / &nbsp; AGENT TRAINING &nbsp; / &nbsp; REDUCED STUDY</sub>

# ReasonRank

Can explaining relevance teach a ranker which passage to read?

[![arXiv](https://img.shields.io/badge/arXiv-2508.07050-b31b1b)](https://arxiv.org/abs/2508.07050) · [ReasonRank: Empowering Passage Ranking with Strong Reasoning Ability](https://arxiv.org/abs/2508.07050)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Pair a supporting passage with a distractor. Alternate their positions so that always choosing the first passage fails.

The supervised stage uses named entities as evidence. Answering a held-out question with tools is a separate transfer test.

| Run | [Settings](experiments.py) |
| --- | --- |
| label | `enabled=False` |
| justify | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/search/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py reasonrank` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/reasonrank && cd reasonrank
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
