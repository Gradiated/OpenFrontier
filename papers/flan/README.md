<sub>2021 &nbsp; / &nbsp; INSTRUCTION TUNING</sub>

# FLAN

Jason W. Wei et al.

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2109.01652"><img src="../../docs/assets/flan-arxiv.svg" alt="arXiv 2109.01652"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Can a model recognize a task it has never seen?

A sentiment classifier can learn that one column contains text and another contains a label. A language model also gets the instruction “Was this review positive?” Teaching several tasks that way lets the model use the wording when it meets a new one.

The example renders each task two ways. The original study held out entire task clusters. ARC and BoolQ give you separate question sets for a smaller transfer test.

**Try this.** Hold out one category from training. Test both a familiar wording and one that never appeared in the examples.

## Quickstart

From the root of an [OpenFrontier clone](https://github.com/Gradiated/OpenFrontier#quickstart), run `uv run verify.py flan` to check the code with synthetic responses.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) to get a standalone training folder.

```sh
grad fork openfrontier/flan && cd flan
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
