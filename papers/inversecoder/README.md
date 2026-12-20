<sub>2024 &nbsp; / &nbsp; AGENT TRAINING &nbsp; / &nbsp; REDUCED STUDY</sub>

# InverseCoder

How do you turn a solution into another useful prompt?

[![arXiv](https://img.shields.io/badge/arXiv-2407.05700-b31b1b)](https://arxiv.org/abs/2407.05700) · [InverseCoder: Unleashing the Power of Instruction-Tuned Code LLMs with Inverse-Instruct](https://arxiv.org/abs/2407.05700)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Use the inverse direction to train a question writer. A good generated specification should let a second programmer recover the behavior without seeing the code.

This comparison trains the inverse model on short paired examples. Full data generation and validation need a separate round.

| Run | [Settings](experiments.py) |
| --- | --- |
| direct | `enabled=False` |
| inverse | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/code-edits/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py inversecoder` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/inversecoder && cd inversecoder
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
