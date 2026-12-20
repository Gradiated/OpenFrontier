<sub>2022 &nbsp; / &nbsp; DATA GENERATION</sub>

# Unnatural Instructions

Or Honovich et al.

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2212.09689"><img src="../../docs/assets/unnatural-instructions-arxiv.svg" alt="arXiv 2212.09689"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## How many ways can you ask for the same thing?

Generate an instruction and solve it once. Then rewrite the question while keeping the answer. A good rewrite gives the model another way to recognize the task. A bad rewrite silently changes the correct answer.

The fork generates tasks from a few examples and adds a paraphrase for each. The same small model performs all three jobs.

**Try this.** Remove paraphrases, then compare the two students on requests with unfamiliar wording.

## Quickstart

From the root of an [OpenFrontier clone](https://github.com/Gradiated/OpenFrontier#quickstart), run `uv run verify.py unnatural-instructions` to check the code with synthetic responses.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) to get a standalone training folder.

```sh
grad fork openfrontier/unnatural-instructions && cd unnatural-instructions
grad run train.py --plan
grad run train.py --check
```

Open [train.py](train.py) to change the method and the budget. The [instructions dataset](../../datasets/instructions/) starts with synthetic examples. Install [uv](https://docs.astral.sh/uv/) before training.

To try real training data, inspect [the pinned databricks/databricks-dolly-15k split](https://huggingface.co/datasets/databricks/databricks-dolly-15k/tree/bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a) and its terms. Prepare a small sample from `train`. Review `train.jsonl` before replacing [train.jsonl](../../datasets/instructions/train.jsonl).

```sh
uv run runtime/prepare.py dolly --limit 128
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
