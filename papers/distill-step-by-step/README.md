<sub>2023 &nbsp; / &nbsp; REASONING</sub>

# Distilling Step-by-Step

Cheng-Yu Hsieh et al.

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2305.02301"><img src="../../docs/assets/distill-step-by-step-arxiv.svg" alt="arXiv 2305.02301"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Should a student always have to show its work?

Give the same problem two labels. One is the answer, the other is a teacher’s explanation. A short prefix tells the student which one to produce. At test time you can ask for just the prediction.

The example uses a causal model and worked math solutions as a substitute for the paper’s classification and reasoning datasets.

**Try this.** Remove the explanation examples. At the same number of updates, compare answer-only accuracy.

## Quickstart

From the root of an [OpenFrontier clone](https://github.com/Gradiated/OpenFrontier#quickstart), run `uv run verify.py distill-step-by-step` to check the code with synthetic responses.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) to get a standalone training folder.

```sh
grad fork openfrontier/distill-step-by-step && cd distill-step-by-step
grad run train.py --plan
grad run train.py --check
```

Open [train.py](train.py) to change the method and the budget. The [worked-math dataset](../../datasets/worked-math/) starts with synthetic examples. Install [uv](https://docs.astral.sh/uv/) before training.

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
