<sub>2023 &nbsp; / &nbsp; PREFERENCE LEARNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# AlpacaFarm

Yann Dubois et al.

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2305.14387"><img src="../../docs/assets/alpacafarm-arxiv.svg" alt="arXiv 2305.14387"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## How much does the simulated reviewer matter?

Ask one reviewer to value precision and another to prefer brevity. On a question with a strict format they may agree, even if they disagree about nearly everything else.

## What the fork runs

Three rubric prompts simulate an annotator pool with the same frozen model. The majority choice trains a preference-filtered student. All candidates are supplied.

**Try this.** Try a single reviewer and measure disagreement after swapping the candidates.

## Quickstart

From the root of an [OpenFrontier clone](https://github.com/Gradiated/OpenFrontier#quickstart), run `uv run verify.py alpacafarm` to check the code with synthetic responses.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) to get a standalone training folder.

```sh
grad fork openfrontier/alpacafarm && cd alpacafarm
grad run train.py --plan
grad run train.py --check
```

Open [train.py](train.py) to change the method. Start with the synthetic [preferences tasks](../../datasets/preferences/train.jsonl) and replace them before drawing conclusions. The example uses Qwen3.5-2B and a short training budget. It does not reproduce the published scores.

Install [uv](https://docs.astral.sh/uv/) for the offline check. To run from Python with the fork’s dependencies, use `grad run train.py --check`. Review the budget in [train.py](train.py). For Cloud, run `grad login` once, then `grad run train.py`. For a local GPU use `grad local up -d`, `grad run train.py --local --plan` and `grad run train.py --local`.

## Compare runs

[ifeval](../../benchmarks/ifeval/) can check transfer to other tasks. These scores answer a different question from the original study.

```sh
grad datasets import benchmark ifeval
grad run benchmarks/ifeval/benchmark.py --latest --limit 8 --plan
```
