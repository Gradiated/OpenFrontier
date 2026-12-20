<sub>2023 &nbsp; / &nbsp; REASONING &nbsp; / &nbsp; REDUCED STUDY</sub>

# MAmmoTH

When should a student see a program instead of a written solution?

[![arXiv](https://img.shields.io/badge/arXiv-2309.05653-b31b1b)](https://arxiv.org/abs/2309.05653) · [MAmmoTH: Building Math Generalist Models through Hybrid Instruction Tuning](https://arxiv.org/abs/2309.05653)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

The same multiplication can be a line of Python or a sentence. Teach both forms with a cue that tells the student which one to write.

Use the hybrid rationale stage on arithmetic. Programs are training targets and never execute.

| Run | [Settings](experiments.py) |
| --- | --- |
| worked | `enabled=False` |
| hybrid | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/worked-math/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py mammoth` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/mammoth && cd mammoth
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
