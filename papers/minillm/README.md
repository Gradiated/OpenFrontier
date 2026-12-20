<sub>2024 &nbsp; / &nbsp; DISTILLATION</sub>

# Knowledge Distillation with Reverse KL (MiniLLM)

MiniLLM uses reverse KL to discourage answers the student favors much more than its teacher does.

Gu et al. · Microsoft Research

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2306.08543"><img src="../../docs/assets/minillm-arxiv.svg" alt="arXiv 2306.08543"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Where does the student disagree with its teacher?

The student generates the tokens. A frozen teacher scores them, and a centered reverse-KL signal discourages tokens the student overestimates. This example isolates that signal and omits the full pretraining mixture. Use models with a shared tokenizer.

**Try an ablation.** Disable center_baseline. Compare the spread of token advantages and the final accuracy.

## Quickstart

From the root of an [OpenFrontier clone](https://github.com/Gradiated/OpenFrontier#quickstart), run `uv run verify.py minillm` to check the code with synthetic responses.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) to get a standalone training folder.

Install [uv](https://docs.astral.sh/uv/) for the isolated Python driver. Forking uses Git. Planning needs neither an account nor a GPU.

```sh
grad fork openfrontier/minillm && cd minillm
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
