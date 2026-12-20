<sub>2022 &nbsp; / &nbsp; INSTRUCTION TUNING</sub>

# Super-NaturalInstructions

Yizhong Wang et al.

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2204.07705"><img src="../../docs/assets/super-natural-instructions-arxiv.svg" alt="arXiv 2204.07705"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What information belongs in a task definition?

“Return a label” leaves a lot open. Naming the category and specifying what the output should contain gives the model a rule it can apply across examples. The useful test is a task whose definition it has never read before.

The fork creates a definition from each task category. Dolly supplies labeled categories for a small transfer experiment.

**Try this.** Remove the category name but keep the output instruction. Measure which part was doing the work.

## Quickstart

From the root of an [OpenFrontier clone](https://github.com/Gradiated/OpenFrontier#quickstart), run `uv run verify.py super-natural-instructions` to check the code with synthetic responses.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) to get a standalone training folder.

```sh
grad fork openfrontier/super-natural-instructions && cd super-natural-instructions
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

[boolq](../../benchmarks/boolq/), [arc_easy](../../benchmarks/arc_easy/), [ifeval](../../benchmarks/ifeval/)

These are small-model transfer checks. Each benchmark declares its decoding settings and grader in `benchmark.py`. They cannot establish the paper’s reported scores. Import the benchmark once per workspace, then preview the same questions for every export. Replace `--plan` with `--wait` to run the evaluation.

```sh
grad datasets import benchmark boolq
grad run benchmarks/boolq/benchmark.py --latest --limit 8 --plan
```

## Edit the Python

Import `train` from [train.py](train.py) to use your own trainer and tasks. To exercise your edits with synthetic responses inside the fork, run `grad run train.py --check`.
