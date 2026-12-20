<sub>2024 &nbsp; / &nbsp; PREFERENCE LEARNING</sub>

# KTO

Kawin Ethayarajh et al.

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2402.01306"><img src="../../docs/assets/kto-arxiv.svg" alt="arXiv 2402.01306"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What if you only have a thumbs-up or a thumbs-down?

A user who downvotes an answer rarely writes a replacement. KTO gives each answer its own gain or loss relative to a reference point. The good and bad answers can therefore contribute separately.

The example breaks balanced pairs into desirable and undesirable observations. It uses a detached batch estimate for the reference point. This differs from estimating KL with shuffled completions.

**Try this.** Double the weight of the negative examples. Does the model become more cautious on ordinary requests?

## Quickstart

From the root of an [OpenFrontier clone](https://github.com/Gradiated/OpenFrontier#quickstart), run `uv run verify.py kto` to check the code with synthetic responses.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) to get a standalone training folder.

```sh
grad fork openfrontier/kto && cd kto
grad run train.py --plan
grad run train.py --check
```

Open [train.py](train.py) to change the method and the budget. The [preferences dataset](../../datasets/preferences/) starts with synthetic examples. Install [uv](https://docs.astral.sh/uv/) before training. This objective also loads PyTorch.

To try real training data, inspect [the pinned Anthropic/hh-rlhf split](https://huggingface.co/datasets/Anthropic/hh-rlhf/tree/09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa) and its terms. Prepare a small sample from `train`. Review `train.jsonl` before replacing [train.jsonl](../../datasets/preferences/train.jsonl).

```sh
uv run runtime/prepare.py hh-helpful --limit 128
cp -i train.jsonl datasets/preferences/train.jsonl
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
