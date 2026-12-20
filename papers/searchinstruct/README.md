<sub>2025 &nbsp; / &nbsp; AGENT TRAINING &nbsp; / &nbsp; REDUCED STUDY</sub>

# SearchInstruct

Can a small domain collection supply its own retrieval instructions?

[![arXiv](https://img.shields.io/badge/arXiv-2509.10708-b31b1b)](https://arxiv.org/abs/2509.10708) · [SearchInstruct: Enhancing Domain Adaptation via Retrieval-Based Instruction Dataset Creation](https://arxiv.org/abs/2509.10708)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Give the model a passage and train it to ask a question whose answer appears in the passage. Pair that with the reverse lookup.

The passages and questions are paired in advance. This tests query generation as auxiliary supervision.

| Run | [Settings](experiments.py) |
| --- | --- |
| lookup | `enabled=False` |
| generate | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/search/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py searchinstruct` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/searchinstruct && cd searchinstruct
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
