<sub>2023 &nbsp; / &nbsp; PREFERENCE LEARNING</sub>

# Direct Preference Optimization

Rafael Rafailov et al.

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2305.18290"><img src="../../docs/assets/dpo-arxiv.svg" alt="arXiv 2305.18290"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What can you learn from two answers to one question?

Suppose the prompt asks for a one-word answer. A reviewer picks “Paris” over a paragraph. DPO measures how the odds of those two answers change relative to the starting model. The starting odds matter. If the model already favored “Paris” ten to one, keeping that ratio earns no improvement.

The fork uses the initial trainer weights as its reference. Try the helpfulness split from Anthropic for a public preference task used in DPO.

**Try this.** Run `grad run beta.py --plan`. Compare β values of 0.01, 0.1 and 0.5. Which one moves the odds furthest?

## Quickstart

From the root of an [OpenFrontier clone](https://github.com/Gradiated/OpenFrontier#quickstart), run `uv run verify.py dpo` to check the code with synthetic responses.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) to get a standalone training folder.

```sh
grad fork openfrontier/dpo && cd dpo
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

Import `train` from [train.py](train.py) to use your own trainer and tasks. To exercise your edits with synthetic responses inside the fork, run `grad run train.py --check`. Edit the named runs in [experiments.py](experiments.py).
