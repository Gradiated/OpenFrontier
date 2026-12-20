<sub>2023 &nbsp; / &nbsp; INSTRUCTION TUNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# Tülu

Yizhong Wang et al.

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2306.04751"><img src="../../docs/assets/tulu-arxiv.svg" alt="arXiv 2306.04751"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes when the training mix gets broader?

Four versions of a formatting request may teach less than four different tasks. Keep the update budget and vary the number of task families.

## What the fork runs

The narrow run draws a single category from the same synthetic collection as the mixed run. It substitutes categories for whole corpora and uses one base model.

**Try this.** Change the narrow category and compare transfer to a held-out family.

## Quickstart

From the root of an [OpenFrontier clone](https://github.com/Gradiated/OpenFrontier#quickstart), run `uv run verify.py tulu` to check the code with synthetic responses.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) to get a standalone training folder.

```sh
grad fork openfrontier/tulu && cd tulu
grad run train.py --plan
grad run train.py --check
```

Open [train.py](train.py) to change the method. Change the comparison in [experiments.py](experiments.py). Start with the synthetic [instructions tasks](../../datasets/instructions/train.jsonl) and replace them before drawing conclusions. The example uses Qwen3.5-2B and a short training budget. It does not reproduce the published scores.

Install [uv](https://docs.astral.sh/uv/) for the offline check. To run from Python with the fork’s dependencies, use `grad run train.py --check`. Review the budget in [train.py](train.py). For Cloud, run `grad login` once, then `grad run train.py`. For a local GPU use `grad local up -d`, `grad run train.py --local --plan` and `grad run train.py --local`.

## Compare runs

[ifeval](../../benchmarks/ifeval/) can check transfer to other tasks. These scores answer a different question from the original study.

```sh
grad datasets import benchmark ifeval
grad run benchmarks/ifeval/benchmark.py --latest --limit 8 --plan
```
