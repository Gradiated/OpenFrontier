<sub>2024 &nbsp; / &nbsp; REINFORCEMENT LEARNING</sub>

# SCoRe

Aviral Kumar et al.

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2409.12917"><img src="../../docs/assets/self-correction-arxiv.svg" alt="arXiv 2409.12917"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What should a model do when its first answer was already right?

Fixing a wrong answer deserves credit. Changing a right answer into a wrong one should cost something. A reward based on the change in correctness separates those cases, even when both revisions look equally confident.

The example trains the second attempt using a progress bonus. It leaves out the first-stage KL constraint and the joint two-turn policy update.

**Try this.** Set the progress bonus to zero. Track wrong-to-right and right-to-wrong changes independently.

## Quickstart

From the root of an [OpenFrontier clone](https://github.com/Gradiated/OpenFrontier#quickstart), run `uv run verify.py self-correction` to check the code with synthetic responses.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) to get a standalone training folder.

```sh
grad fork openfrontier/self-correction && cd self-correction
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

Import `train` from [train.py](train.py) to use your own trainer and tasks. To exercise your edits with synthetic responses inside the fork, run `grad run train.py --check`.
