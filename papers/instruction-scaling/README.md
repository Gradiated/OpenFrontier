<sub>2023 &nbsp; / &nbsp; INSTRUCTION TUNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# Instruction data scaling

Would four more questions help more than repeating the same four?

[![arXiv](https://img.shields.io/badge/arXiv-2303.14742-b31b1b)](https://arxiv.org/abs/2303.14742) · [Exploring the Impact of Instruction Data Scaling on Large Language Models: An Empirical Study on Real-World Use Cases](https://arxiv.org/abs/2303.14742)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Compare one quarter of the training questions to the full pool with the optimizer budget held fixed. The smaller pool cycles more often.

Study the number of unique instructions under a fixed training budget. The starter pool covers several different skills.

| Run | [Settings](experiments.py) |
| --- | --- |
| full | `enabled=False` |
| quarter | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/instructions/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py instruction-scaling` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/instruction-scaling && cd instruction-scaling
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
