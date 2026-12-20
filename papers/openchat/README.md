<sub>2023 &nbsp; / &nbsp; INSTRUCTION TUNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# OpenChat

Can a quality tag make imperfect answers useful?

[![arXiv](https://img.shields.io/badge/arXiv-2309.11235-b31b1b)](https://arxiv.org/abs/2309.11235) · [OpenChat: Advancing Open-source Language Models with Mixed-Quality Data](https://arxiv.org/abs/2309.11235)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Mix accepted and rejected replies in both runs. Tell one model which replies came from the better source and weight those replies more heavily.

Two copies of the preferred example approximate a two-to-one source weight. Use the expert tag when testing the conditioned model.

| Run | [Settings](experiments.py) |
| --- | --- |
| mixed | `enabled=False` |
| conditioned | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/preferences/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py openchat` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/openchat && cd openchat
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
