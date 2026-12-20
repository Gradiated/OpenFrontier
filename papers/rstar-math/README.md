<sub>2025 &nbsp; / &nbsp; REASONING &nbsp; / &nbsp; REDUCED STUDY</sub>

# rStar-Math

Xinyu Guan et al.

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2501.04519"><img src="../../docs/assets/rstar-math-arxiv.svg" alt="arXiv 2501.04519"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Would you rather rank two steps or assign each one a grade?

A partly correct step is hard to score in isolation. If one prefix leads to more successful answers than the other, we can still learn their relative order.

## What the fork runs

A process preference judge compares two supplied branches by rollout success. Ties are explicit. Code execution and multi-round tree construction are omitted.

**Try this.** Keep only large value gaps and measure how much training data survives.

## Quickstart

From the root of an [OpenFrontier clone](https://github.com/Gradiated/OpenFrontier#quickstart), run `uv run verify.py rstar-math` to check the code with synthetic responses.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) to get a standalone training folder.

```sh
grad fork openfrontier/rstar-math && cd rstar-math
grad run train.py --plan
grad run train.py --check
```

Open [train.py](train.py) to change the method. Start with the synthetic [worked-math tasks](../../datasets/worked-math/train.jsonl) and replace them before drawing conclusions. The example uses Qwen3.5-2B and a short training budget. It does not reproduce the published scores.

Install [uv](https://docs.astral.sh/uv/) for the offline check. To run from Python with the fork’s dependencies, use `grad run train.py --check`. Review the budget in [train.py](train.py). For Cloud, run `grad login` once, then `grad run train.py`. For a local GPU use `grad local up -d`, `grad run train.py --local --plan` and `grad run train.py --local`.
