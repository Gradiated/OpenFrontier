<sub>2024 &nbsp; / &nbsp; DATA GENERATION &nbsp; / &nbsp; REDUCED STUDY</sub>

# CodecLM

Can a short description of a task generate a useful new request?

[![arXiv](https://img.shields.io/badge/arXiv-2404.05875-b31b1b)](https://arxiv.org/abs/2404.05875) · [CodecLM: Aligning Language Models with Tailored Synthetic Data](https://arxiv.org/abs/2404.05875)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Encode the skill and output format separately. Have the student decode the pair into an instruction and then generate a matching answer.

Skill tags replace a learned encoder. The student performs both generation passes without the larger pipeline’s contrastive filtering.

| Run | [Settings](experiments.py) |
| --- | --- |
| original | `enabled=False` |
| decode | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/instructions/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py codeclm` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/codeclm && cd codeclm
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
