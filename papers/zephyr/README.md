<sub>2023 &nbsp; / &nbsp; PREFERENCE LEARNING</sub>

# Zephyr

Lewis Tunstall et al.

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2310.16944"><img src="../../docs/assets/zephyr-arxiv.svg" alt="arXiv 2310.16944"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Why train on a conversation before comparing answers?

First the model learns how an assistant replies. Then it sees two replies to the same request and learns which one a judge preferred. The second stage is where a good answer gets compared against a plausible alternative.

The original pipeline used UltraChat and UltraFeedback. This shorter run uses the chosen responses for the first stage and keeps the initial reference frozen across both stages.

**Try this.** Start preference training immediately. Compare the first ten replies with the two-stage run.

## Quickstart

From the root of an [OpenFrontier clone](https://github.com/Gradiated/OpenFrontier#quickstart), run `uv run verify.py zephyr` to check the code with synthetic responses.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) to get a standalone training folder.

```sh
grad fork openfrontier/zephyr && cd zephyr
grad run train.py --plan
grad run train.py --check
```

Open [train.py](train.py) to change the method and the budget. The [preferences dataset](../../datasets/preferences/) starts with synthetic examples. Install [uv](https://docs.astral.sh/uv/) before training. This objective also loads PyTorch.

To try real training data, inspect [the pinned HuggingFaceH4/ultrafeedback_binarized split](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized/tree/3949bf5f8c17c394422ccfab0c31ea9c20bdeb85) and its terms. Prepare a small sample from `train_prefs`. Review `train.jsonl` before replacing [train.jsonl](../../datasets/preferences/train.jsonl).

```sh
uv run runtime/prepare.py ultrafeedback --limit 128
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
