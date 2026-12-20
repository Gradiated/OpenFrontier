<sub>2025 &nbsp; / &nbsp; REINFORCEMENT LEARNING</sub>

# GRPO Done Right (Dr. GRPO)

Dr. GRPO keeps **long mistakes** from getting a lighter penalty per token.

Liu et al. · Sea AI Lab · [Authors’ code](https://github.com/sail-sg/understand-r1-zero)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2503.20783"><img src="../../docs/assets/dr-grpo-arxiv.svg" alt="arXiv 2503.20783"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Why do wrong answers get longer?

Imagine a model makes the same mistake in 100 tokens and again in 400. GRPO divides the penalty by the answer length. With the same penalty, each token in the longer answer gets only a quarter of the weight. Dr. GRPO divides by a fixed token budget, so both answers get the same weight per token.

The other change is how Dr. GRPO compares answers to the same question. It subtracts the average reward and skips the division by the group’s standard deviation.

```diff
- advantage = (reward - group_mean) / group_std
+ advantage = reward - group_mean

- token_weight = advantage / response_length
+ token_weight = advantage / max_tokens
```

In [Figure 8](https://arxiv.org/pdf/2503.20783#page=15), the two variants that used a fixed divisor produced shorter answers. Both also beat GRPO on average benchmark accuracy.

**Does that hold for a 2B model?** Compare GRPO and Dr. GRPO on the same [MATH500](../../benchmarks/math500/) problems. Look for shorter mistakes without a drop in accuracy.

## Which change matters?

The default comparison trains two models from the same starting weights. The four-run ablation changes one term at a time. If the two middle runs move in different directions, the headline comparison alone would hide it.

| Run | Divide by reward spread | Divide by answer length |
| --- | --- | --- |
| `grpo` | Yes | Yes |
| `fixed-length` | Yes | No |
| `center-only` | No | Yes |
| `dr-grpo` | No | No |

A question where every response gets the same reward contributes zero gradient. Its responses still count in the average. A whole batch of ties skips the optimizer step.

Inside the fork, run `grad run ablation.py --plan` to preview all four. Remove `--plan` to train. Later, `grad run benchmarks/math500/benchmark.py --latest --limit 8 --plan` selects the most recent complete comparison. Run it before training another variant.

For a second question, try `grad run long_answers.py --plan`. Does length bias get worse when the model has 1,024 tokens to spend?

## Quickstart

From the root of an [OpenFrontier clone](https://github.com/Gradiated/OpenFrontier#quickstart), run `uv run verify.py dr-grpo` to check the code with synthetic responses.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) to get a standalone training folder.

Install [uv](https://docs.astral.sh/uv/) for the isolated Python driver. Forking uses Git. Planning needs neither an account nor a GPU.

```sh
grad fork openfrontier/dr-grpo && cd dr-grpo
grad run train.py --plan
grad run train.py --check
```

Read [train.py](train.py) before training. Edit the 16 example questions in [train.jsonl](../../datasets/math-reasoning/train.jsonl). The [math scorer](../../environments/math-reasoning/environment.py) works with any file of prompt and answer pairs.

### Try a change for free

These scripts use synthetic responses with `--check`. The two-run comparison checks the endpoints. The four-run ablation also isolates each change. The last script gives both methods 1,024 tokens.

```sh
grad run train.py --check
grad run ablation.py --check
grad run long_answers.py --check
```

Change one row in `datasets/math-reasoning/train.jsonl` to `{"prompt":"What is 19 times 6?","answer":"114"}`. Set `group_size=8` in `train.py` and rerun the first command. Compare the dataset hash and the sampling settings printed at the end. The synthetic policy knows the references. Its rewards test the wiring and tell you nothing about model quality.

To compare another training split, put it in `datasets/mine/train.jsonl` and set `dataset="mine"`. Keep the math environment unchanged. No export or Docker build is involved.

Read [ablation.py](ablation.py) or [long_answers.py](long_answers.py) to write a new comparison. Pass a dictionary of labels and keyword arguments to `run(train, runs=...)`. No registration step is needed. A Python `--plan` executes local imports and binds arguments. Review scripts before running them, including with `--plan`.

**Grad Cloud.** Run `grad login` once. Training and evaluation share that login. Review the budget and run `grad run train.py`. Keep your terminal open while the driver runs.

**Local GPU.** Run `grad local up -d`, then `grad run train.py --local --plan` and `grad run train.py --local`. Both targets use the interactive Trainer. The driver writes run IDs and exported artifact references to `.grad/runs/`.

## Branch from an update

The default is four updates. For a longer run, inspect the configuration with
`grad run train.py --max-steps 100 --plan`. Remove `--plan` only when ready
to pay for training. The cap still applies and can stop a run early.
The driver saves completed updates 2, 32 and the final step when reached.
Skipped tied batches advance the data cursor without advancing the optimizer.

Use `grad runs list` to find the trainer ID. In a different directory,
`grad fork PROJECT --run TRAINER_ID --step 32` prepares a new checkout.
Only the selected variant runs. Change `group_size=4` to `group_size=8`
and inspect `grad run train.py --plan`. A target of 100 leaves 68 updates.
The driver keeps the model, task order, seed and token budget of the parent.
For different training rows start from base weights.

With a trusted portable record, use `grad run train.py --from baseline@32 --local`
against a compatible local backend. For a parent comparison the original
final adapter must be available as well. A synthetic check exercises one
update with fixture answers and never restores model state.

## Benchmarks

Import [MATH500](../../benchmarks/math500/) once per workspace. Preview the exact checkpoints from your last successful training run, then compare them on the same eight questions.

```sh
grad datasets import benchmark math500
grad run benchmarks/math500/benchmark.py --latest --limit 8 --plan
grad run benchmarks/math500/benchmark.py --latest --limit 8 --wait
```

Remove `--limit 8` for the full set. To switch to [GSM8K](../../benchmarks/gsm8k/), import `gsm8k` and use `grad run benchmarks/gsm8k/benchmark.py --latest --limit 8 --plan`. Use `--models name@version` instead of `--latest` to revisit an older checkpoint.

Evaluation has a separate sampler budget. Keep the terminal open. For local runs, import with `grad --profile local` and pass `--local` to the evaluation script.

## Models and datasets

This small-model example uses Qwen3.5-2B and synthetic math tasks. It demonstrates the method and makes no claim to reproduce the published scores. The authors used Qwen2.5-1.5B and a mix of ASDiv, MATH and AIME problems for Figure 8.

## When to use it

Try Dr. GRPO when your model spends more tokens on problems it still gets wrong. Compare lengths on the problems both models missed and count answers that hit the token limit.

## Edit the Python

Import `train` from [train.py](train.py) to use your own trainer and tasks. To exercise your edits with synthetic responses inside the fork, run `grad run train.py --check`. Edit the named runs in [experiments.py](experiments.py). The group-size comparison uses ordinary Python. Run `grad run experiments.py --plan` to see the arguments for groups of 4, 8 and 16.
