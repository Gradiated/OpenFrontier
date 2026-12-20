<sub>2023 &nbsp; / &nbsp; INSTRUCTION TUNING</sub>

# Instruction Tuning with GPT-4

Baolin Peng et al.

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2304.03277"><img src="../../docs/assets/gpt4-instructions-arxiv.svg" alt="arXiv 2304.03277"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What if you keep the questions and change the teacher?

Two teachers can answer the same instruction with different levels of detail. Holding the question fixed lets you study what the student picks up from the answer alone. The paper released GPT-4 responses to an existing instruction set.

Use the pinned Alpaca GPT-4 conversion for teacher targets. The small starter file only checks that the training loop works.

**Try this.** Prepare `alpaca` and `gpt4` separately. Match prompts before training and compare responses to the same held-out questions.

## Quickstart

From the root of an [OpenFrontier clone](https://github.com/Gradiated/OpenFrontier#quickstart), run `uv run verify.py gpt4-instructions` to check the code with synthetic responses.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) to get a standalone training folder.

```sh
grad fork openfrontier/gpt4-instructions && cd gpt4-instructions
grad run train.py --plan
grad run train.py --check
```

Open [train.py](train.py) to change the method and the budget. The [instructions dataset](../../datasets/instructions/) starts with synthetic examples. Install [uv](https://docs.astral.sh/uv/) before training.

To try real training data, inspect [the pinned vicgalle/alpaca-gpt4 split](https://huggingface.co/datasets/vicgalle/alpaca-gpt4/tree/f7e3ded725cb81e8e564e32feb12860f376f2b51) and its terms. Prepare a small sample from `train`. Review `train.jsonl` before replacing [train.jsonl](../../datasets/instructions/train.jsonl).

```sh
uv run runtime/prepare.py gpt4 --limit 128
cp -i train.jsonl datasets/instructions/train.jsonl
grad run train.py --plan
```

For Cloud, run `grad login` once, then `grad run train.py`. For a local GPU use `grad local up -d`, `grad run train.py --local --plan`, then `grad run train.py --local`. The driver saves the plan and export references under `.grad/runs/`. Keep the terminal open.

## Compare runs

[ifeval](../../benchmarks/ifeval/), [truthfulqa_mc1](../../benchmarks/truthfulqa_mc1/), [mmlu](../../benchmarks/mmlu/)

These are small-model transfer checks. Each benchmark declares its decoding settings and grader in `benchmark.py`. They cannot establish the paper’s reported scores. Import the benchmark once per workspace, then preview the same questions for every export. Replace `--plan` with `--wait` to run the evaluation.

```sh
grad datasets import benchmark ifeval
grad run benchmarks/ifeval/benchmark.py --latest --limit 8 --plan
```

## Edit the Python

Import `train` from [train.py](train.py) to use your own trainer and tasks. To exercise your edits with synthetic responses inside the fork, run `grad run train.py --check`.
