<sub>2024 &nbsp; / &nbsp; REASONING &nbsp; / &nbsp; REDUCED STUDY</sub>

# Qwen2.5-Math

An Yang et al.

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2409.12122"><img src="../../docs/assets/qwen-math-arxiv.svg" alt="arXiv 2409.12122"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Can a model improve the examples it trains on?

Sample several solutions, rank them and teach the best one back to the model. The next batch comes from the updated model, so a good early answer can change what the learner sees later.

## What the fork runs

This isolates iterative supervised data improvement. A mathematical verifier and a length tie-break replace the learned reward model.

**Try this.** Keep all correct solutions and compare with choosing the shortest.

## Quickstart

From the root of an [OpenFrontier clone](https://github.com/Gradiated/OpenFrontier#quickstart), run `uv run verify.py qwen-math` to check the code with synthetic responses.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) to get a standalone training folder.

```sh
grad fork openfrontier/qwen-math && cd qwen-math
grad run train.py --plan
grad run train.py --check
```

Open [train.py](train.py) to change the method. Start with the synthetic [math-reasoning tasks](../../datasets/math-reasoning/train.jsonl) and replace them before drawing conclusions. The example uses Qwen3.5-2B and a short training budget. It does not reproduce the published scores.

Install [uv](https://docs.astral.sh/uv/) for the offline check. To run from Python with the fork’s dependencies, use `grad run train.py --check`. Review the budget in [train.py](train.py). For Cloud, run `grad login` once, then `grad run train.py`. For a local GPU use `grad local up -d`, `grad run train.py --local --plan` and `grad run train.py --local`.

## Compare runs

[math500](../../benchmarks/math500/), [gsm8k](../../benchmarks/gsm8k/) can check transfer to other tasks. These scores answer a different question from the original study.

```sh
grad datasets import benchmark math500
grad run benchmarks/math500/benchmark.py --latest --limit 8 --plan
```
