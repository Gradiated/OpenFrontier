<sub>2024 &nbsp; / &nbsp; INSTRUCTION TUNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# A Pinch of Multilinguality

How many translated instructions does a student need?

[![arXiv](https://img.shields.io/badge/arXiv-2401.01854-b31b1b)](https://arxiv.org/abs/2401.01854) · [Multilingual Instruction Tuning With Just a Pinch of Multilinguality](https://arxiv.org/abs/2401.01854)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Replace one English example in eight with a translated one. Keep the other seven and the total training budget fixed.

A tiny parallel corpus makes the replacement visible. Test across languages before drawing conclusions about cross-lingual transfer.

| Run | [Settings](experiments.py) |
| --- | --- |
| english | `enabled=False` |
| pinch | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/multilingual/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py pinch` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/pinch && cd pinch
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
