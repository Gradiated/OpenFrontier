<sub>2024 &nbsp; / &nbsp; INSTRUCTION TUNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# ZIP-FIT

Which examples compress well alongside a target instruction?

[![arXiv](https://img.shields.io/badge/arXiv-2410.18194-b31b1b)](https://arxiv.org/abs/2410.18194) · [ZIP-FIT: Embedding-Free Data Selection via Compression-Based Alignment](https://arxiv.org/abs/2410.18194)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Compress a reference request together with each candidate. Favor examples that share more structure with the reference.

The reference is an authored unit conversion request. The score uses normalized compression distance with gzip on small strings.

| Run | [Settings](experiments.py) |
| --- | --- |
| first | `enabled=False` |
| compression | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/preferences/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py zip-fit` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad papers fork zip-fit
cd zip-fit
grad train --plan
grad papers check
grad train
```

Use [ifeval](../../benchmarks/ifeval/) as a separate transfer check. Import it once per workspace and inspect the evaluation budget before running.

```sh
grad datasets import benchmark ifeval
grad eval --latest --limit 8 --plan
grad eval --latest --limit 8 --wait
```
