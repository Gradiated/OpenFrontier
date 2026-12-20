<sub>2023 &nbsp; / &nbsp; REASONING &nbsp; / &nbsp; REDUCED STUDY</sub>

# Learning From Mistakes

Does a wrong calculation help a student see the right operation?

[![arXiv](https://img.shields.io/badge/arXiv-2310.20689-b31b1b)](https://arxiv.org/abs/2310.20689) · [Learning From Mistakes Makes LLM Better Reasoner](https://arxiv.org/abs/2310.20689)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

The proposed solution adds pears after a sale. Attach feedback to that operation before asking the student to repair it.

This runs the feedback-conditioned correction stage on labeled arithmetic mistakes.

| Run | [Settings](experiments.py) |
| --- | --- |
| worked | `enabled=False` |
| feedback | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/worked-math/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py learning-from-mistakes` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/learning-from-mistakes && cd learning-from-mistakes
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
