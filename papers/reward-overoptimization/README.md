<sub>2022 &nbsp; / &nbsp; PREFERENCE LEARNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# Reward Overoptimization

Leo Gao et al.

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2210.10760"><img src="../../docs/assets/reward-overoptimization-arxiv.svg" alt="arXiv 2210.10760"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Can more samples make the chosen answer worse?

A grader that rewards elaborate formatting may like the longest answer in the group. With more attempts, the model gets more chances to impress that grader while missing the answer.

## What the fork runs

Compare best-of-one with best-of-four using a deliberately imperfect proxy. Track the selected answer’s math reward separately, then fit that answer. Both scores are rules in place of neural reward models.

**Try this.** Remove the length bonus and inspect the gap between the proxy and the verifier.

## Quickstart

From the root of an [OpenFrontier clone](https://github.com/Gradiated/OpenFrontier#quickstart), run `uv run verify.py reward-overoptimization` to check the code with synthetic responses.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) to get a standalone training folder.

```sh
grad fork openfrontier/reward-overoptimization && cd reward-overoptimization
grad run train.py --plan
grad run train.py --check
```

Open [train.py](train.py) to change the method. Change the comparison in [experiments.py](experiments.py). Start with the synthetic [math-reasoning tasks](../../datasets/math-reasoning/train.jsonl) and replace them before drawing conclusions. The example uses Qwen3.5-2B and a short training budget. It does not reproduce the published scores.

Install [uv](https://docs.astral.sh/uv/) for the offline check. To run from Python with the fork’s dependencies, use `grad run train.py --check`. Review the budget in [train.py](train.py). For Cloud, run `grad login` once, then `grad run train.py`. For a local GPU use `grad local up -d`, `grad run train.py --local --plan` and `grad run train.py --local`.

## Compare runs

[math500](../../benchmarks/math500/), [gsm8k](../../benchmarks/gsm8k/) can check transfer to other tasks. These scores answer a different question from the original study.

```sh
grad datasets import benchmark math500
grad run benchmarks/math500/benchmark.py --latest --limit 8 --plan
```
