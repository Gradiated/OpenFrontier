<sub>2023 &nbsp; / &nbsp; INSTRUCTION TUNING</sub>

# Instruction Following Difficulty

Ming Li et al.

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2308.12032"><img src="../../docs/assets/ifd-arxiv.svg" alt="arXiv 2308.12032"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## How much does the question help predict its answer?

Score a response once with its instruction and once without it. If the instruction barely helps, the example may be challenging. If it makes the answer less likely, the pair may be mismatched.

The fork compares mean negative log likelihood with a real and empty user message. It keeps the harder half of the usable examples and scores with the initial model.

**Try this.** Train on the easier half instead. Use the same number of examples and report the cost of the selection pass.

## Quickstart

From the root of an [OpenFrontier clone](https://github.com/Gradiated/OpenFrontier#quickstart), run `uv run verify.py ifd` to check the code with synthetic responses.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) to get a standalone training folder.

```sh
grad fork openfrontier/ifd && cd ifd
grad run train.py --plan
grad run train.py --check
```

Open [train.py](train.py) to change the method and the budget. The [instructions dataset](../../datasets/instructions/) starts with synthetic examples. Install [uv](https://docs.astral.sh/uv/) before training.

To try real training data, inspect [the pinned tatsu-lab/alpaca split](https://huggingface.co/datasets/tatsu-lab/alpaca/tree/dce01c9b08f87459cf36a430d809084718273017) and its terms. Prepare a small sample from `train`. Review `train.jsonl` before replacing [train.jsonl](../../datasets/instructions/train.jsonl).

```sh
uv run runtime/prepare.py alpaca --limit 128
cp -i train.jsonl datasets/instructions/train.jsonl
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
