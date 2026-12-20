<sub>2025 &nbsp; / &nbsp; REASONING &nbsp; / &nbsp; REDUCED STUDY</sub>

# Light-R1

Does the order of short and long examples matter?

[![arXiv](https://img.shields.io/badge/arXiv-2503.10460-b31b1b)](https://arxiv.org/abs/2503.10460) · [Light-R1: Curriculum SFT, DPO and RL for Long COT from Scratch and Beyond](https://arxiv.org/abs/2503.10460)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Start with answers and then introduce worked traces. A stage boundary lets you inspect whether the student keeps answering directly.

This isolates the SFT curriculum. The preference and RL stages are omitted.

| Run | [Settings](experiments.py) |
| --- | --- |
| worked | `enabled=False` |
| curriculum | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/worked-math/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py light-r1` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/light-r1 && cd light-r1
grad run train.py --plan
grad run train.py --check
grad run train.py
```

Use [gsm8k](../../benchmarks/gsm8k/) as a separate transfer check. Import it once per workspace and inspect the evaluation budget before running.

```sh
grad datasets import benchmark gsm8k
grad run benchmarks/gsm8k/benchmark.py --latest --limit 8 --plan
grad run benchmarks/gsm8k/benchmark.py --latest --limit 8 --wait
```
