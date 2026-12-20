<sub>2025 &nbsp; / &nbsp; REINFORCEMENT LEARNING</sub>

# SFT Memorizes, RL Generalizes

Tianzhe Chu et al.

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2501.17161"><img src="../../docs/assets/sft-vs-rl-arxiv.svg" alt="arXiv 2501.17161"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What happens when the test questions look different?

One student sees worked solutions. Another tries the questions and gets credit for correct answers. Give both the same starting weights, then change the test distribution. A familiar benchmark alone cannot tell you which one transfers better.

Two runs compare SFT with GRPO on the same questions. The original study included rule-based games. This is a math transfer test. Equal steps do not imply equal sampling cost.

**Try this.** Train on GSM8K and compare both exports on GSM8K and MATH500. Report the two gaps separately.

## Quickstart

From the root of an [OpenFrontier clone](https://github.com/Gradiated/OpenFrontier#quickstart), run `uv run verify.py sft-vs-rl` to check the code with synthetic responses.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) to get a standalone training folder.

```sh
grad fork openfrontier/sft-vs-rl && cd sft-vs-rl
grad run train.py --plan
grad run train.py --check
```

Open [train.py](train.py) to change the method and the budget. The [worked-math environment](../../environments/worked-math/) starts with synthetic examples. Install [uv](https://docs.astral.sh/uv/) before training.

To try real training data, inspect [the pinned openai/gsm8k split](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866) and its terms. Prepare a small sample from `train`. Review `train.jsonl` before replacing [train.jsonl](../../datasets/worked-math/train.jsonl).

```sh
uv run runtime/prepare.py gsm8k --limit 128
cp -i train.jsonl datasets/worked-math/train.jsonl
grad run train.py --plan
```

For Cloud, run `grad login` once, then `grad run train.py`. For a local GPU use `grad local up -d`, `grad run train.py --local --plan`, then `grad run train.py --local`. The driver saves the plan and export references under `.grad/runs/`. Keep the terminal open.

## Compare runs

[gsm8k](../../benchmarks/gsm8k/), [math500](../../benchmarks/math500/)

These are small-model transfer checks. Each benchmark declares its decoding settings and grader in `benchmark.py`. They cannot establish the paper’s reported scores. Import the benchmark once per workspace, then preview the same questions for every export. Replace `--plan` with `--wait` to run the evaluation.

```sh
grad datasets import benchmark gsm8k
grad run benchmarks/gsm8k/benchmark.py --latest --limit 8 --plan
```

## Edit the Python

Import `train` from [train.py](train.py) to use your own trainer and tasks. To exercise your edits with synthetic responses inside the fork, run `grad run train.py --check`. Edit the named runs in [experiments.py](experiments.py).
