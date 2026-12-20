<sub>2023 &nbsp; / &nbsp; AGENT TRAINING &nbsp; / &nbsp; REDUCED STUDY</sub>

# Toolformer

Timo Schick et al.

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2302.04761"><img src="../../docs/assets/toolformer-arxiv.svg" alt="arXiv 2302.04761"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## How can the model tell whether a tool helped?

Hide the last number in a calculation. Compare how surprising that number is with and without a calculator result. A useful call makes the rest of the text easier to predict.

## What the fork runs

For supplied candidate expressions, score the answer with the result, with the call alone and with neither. Keep calls that clear the loss-improvement threshold. The calculator grammar replaces arbitrary tools.

**Try this.** Raise the minimum gain and count how many calls survive.

## Quickstart

From the root of an [OpenFrontier clone](https://github.com/Gradiated/OpenFrontier#quickstart), run `uv run verify.py toolformer` to check the code with synthetic responses.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) to get a standalone training folder.

```sh
grad fork openfrontier/toolformer && cd toolformer
grad run train.py --plan
grad run train.py --check
```

Open [train.py](train.py) to change the method. Start with the synthetic [arithmetic-tool tasks](../../datasets/arithmetic-tool/train.jsonl) and replace them before drawing conclusions. The example uses Qwen3.5-2B and a short training budget. It does not reproduce the published scores.

Install [uv](https://docs.astral.sh/uv/) for the offline check. To run from Python with the fork’s dependencies, use `grad run train.py --check`. Review the budget in [train.py](train.py). For Cloud, run `grad login` once, then `grad run train.py`. For a local GPU use `grad local up -d`, `grad run train.py --local --plan` and `grad run train.py --local`.

## Compare runs

[gsm8k](../../benchmarks/gsm8k/) can check transfer to other tasks. These scores answer a different question from the original study.

```sh
grad datasets import benchmark gsm8k
grad run benchmarks/gsm8k/benchmark.py --latest --limit 8 --plan
```
