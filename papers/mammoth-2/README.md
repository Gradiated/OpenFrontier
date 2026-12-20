<sub>2024 &nbsp; / &nbsp; DATA GENERATION &nbsp; / &nbsp; REDUCED STUDY</sub>

# MAmmoTH2

How much cleanup does an extracted question need?

[![arXiv](https://img.shields.io/badge/arXiv-2405.03548-b31b1b)](https://arxiv.org/abs/2405.03548) · [MAmmoTH2: Scaling Instructions from the Web](https://arxiv.org/abs/2405.03548)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Recover an exercise from a short page with distracting text. Train on the extracted question and retain the known solution.

The source pages are synthetic. This isolates instruction extraction from web retrieval and the subsequent refinement pipeline.

| Run | [Settings](experiments.py) |
| --- | --- |
| raw | `enabled=False` |
| extract | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/worked-math/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py mammoth-2` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/mammoth-2 && cd mammoth-2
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
