<sub>2024 &nbsp; / &nbsp; DISTILLATION</sub>

# Generalized Knowledge Distillation (GKD)

The student writes its own answer and learns what the teacher would predict next at each step.

Agarwal et al. · Google DeepMind

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2306.13649"><img src="../../docs/assets/gkd-arxiv.svg" alt="arXiv 2306.13649"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Who should write the training answers?

The student samples an answer. A frozen larger teacher scores the tokens along that same path. This example uses the sampled Jensen–Shannon objective on student rollouts only. Both models must share a tokenizer.

**Try an ablation.** Change jsd to reverse_kl. Keep the student, teacher and tasks fixed.

## Quickstart

From the root of an [OpenFrontier clone](https://github.com/Gradiated/OpenFrontier#quickstart), run `uv run verify.py gkd` to check the code with synthetic responses.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) to get a standalone training folder.

Install [uv](https://docs.astral.sh/uv/) for the isolated Python driver. Forking uses Git. Planning needs neither an account nor a GPU.

```sh
grad fork openfrontier/gkd && cd gkd
grad run train.py --plan
grad run train.py --check
```

Read [train.py](train.py) before training. The [math dataset](../../datasets/math-reasoning/) includes 16 example questions. Replace its [train.jsonl](../../datasets/math-reasoning/train.jsonl) with your own training data for a meaningful comparison.

**Grad Cloud.** Run `grad login` once. Training and evaluation share that login. Review the budget and run `grad run train.py`. Keep your terminal open while the driver runs.

**Local GPU.** Run `grad local up -d`, then `grad run train.py --local --plan` and `grad run train.py --local`. Both targets use the interactive Trainer. The driver writes run IDs and exported artifact references to `.grad/runs/`.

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

This small-model example uses Qwen3.5-2B with a Qwen3.5-4B teacher and synthetic math tasks. It demonstrates the method and makes no claim to reproduce the published scores.

## Edit the Python

Import `train` from [train.py](train.py) to use your own trainer and tasks. To exercise your edits with synthetic responses inside the fork, run `grad run train.py --check`.
