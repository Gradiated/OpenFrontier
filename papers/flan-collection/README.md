<sub>2023 &nbsp; / &nbsp; INSTRUCTION TUNING</sub>

# The Flan Collection

Shayne Longpre et al.

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2301.13688"><img src="../../docs/assets/flan-collection-arxiv.svg" alt="arXiv 2301.13688"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Can a task teach something in reverse?

Given “January” as the answer, many questions would work. One is “What month starts the year?” Swapping inputs and outputs gives the model a second task, but the reverse direction can be ambiguous.

This isolates input inversion. The paper also studied task balancing, prompt diversity and mixtures of zero-shot and few-shot examples.

**Try this.** Remove inversions for ambiguous outputs such as “yes.” Keep them for outputs that identify the question more precisely.

## Quickstart

From the root of an [OpenFrontier clone](https://github.com/Gradiated/OpenFrontier#quickstart), run `uv run verify.py flan-collection` to check the code with synthetic responses.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) to get a standalone training folder.

```sh
grad fork openfrontier/flan-collection && cd flan-collection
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

[arc_challenge](../../benchmarks/arc_challenge/), [boolq](../../benchmarks/boolq/), [mmlu](../../benchmarks/mmlu/), [hellaswag](../../benchmarks/hellaswag/), [winogrande](../../benchmarks/winogrande/), [arc_easy](../../benchmarks/arc_easy/), [openbookqa](../../benchmarks/openbookqa/), [commonsense_qa](../../benchmarks/commonsense_qa/)

These are small-model transfer checks. Each benchmark declares its decoding settings and grader in `benchmark.py`. They cannot establish the paper’s reported scores. Import the benchmark once per workspace, then preview the same questions for every export. Replace `--plan` with `--wait` to run the evaluation.

```sh
grad datasets import benchmark arc_challenge
grad run benchmarks/arc_challenge/benchmark.py --latest --limit 8 --plan
```

## Edit the Python

Import `train` from [train.py](train.py) to use your own trainer and tasks. To exercise your edits with synthetic responses inside the fork, run `grad run train.py --check`.
