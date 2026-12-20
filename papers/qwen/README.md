<sub>2023 &nbsp; / &nbsp; INSTRUCTION TUNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# Qwen · multilingual instruction mixing

How does the sampling distribution change exposure to different languages?

[![arXiv](https://img.shields.io/badge/arXiv-2309.16609-b31b1b)](https://arxiv.org/abs/2309.16609) · [Qwen Technical Report](https://arxiv.org/abs/2309.16609)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Hold the underlying parallel questions fixed. Compare an English-heavy mixture with equal exposure per language.

The language mix is illustrative. The original model and its full training corpus are outside this small post-training comparison.

| Run | [Settings](experiments.py) |
| --- | --- |
| english-heavy | `enabled=False` |
| balanced | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/multilingual/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py qwen` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/qwen && cd qwen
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
