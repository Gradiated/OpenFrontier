<sub>2022 &nbsp; / &nbsp; PREFERENCE LEARNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# Helpful and Harmless RLHF

Yuntao Bai et al.

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2204.05862"><img src="../../docs/assets/hh-rlhf-arxiv.svg" alt="arXiv 2204.05862"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Would a reviewer choose the useful answer or the cautious one?

A quick answer can be useful and still ignore consent. Separate the two judgments and look for pairs where they disagree.

## What the fork runs

This fits two kinds of verbal preference judgments using supplied helpfulness and privacy scores. The safety domain is narrow and there is no downstream PPO stage.

**Try this.** Compare the same pairs under the two criteria.

## Quickstart

From the root of an [OpenFrontier clone](https://github.com/Gradiated/OpenFrontier#quickstart), run `uv run verify.py hh-rlhf` to check the code with synthetic responses.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) to get a standalone training folder.

```sh
grad fork openfrontier/hh-rlhf && cd hh-rlhf
grad run train.py --plan
grad run train.py --check
```

Open [train.py](train.py) to change the method. Change the comparison in [experiments.py](experiments.py). Start with the synthetic [feedback tasks](../../datasets/feedback/train.jsonl) and replace them before drawing conclusions. The example uses Qwen3.5-2B and a short training budget. It does not reproduce the published scores.

Install [uv](https://docs.astral.sh/uv/) for the offline check. To run from Python with the fork’s dependencies, use `grad run train.py --check`. Review the budget in [train.py](train.py). For Cloud, run `grad login` once, then `grad run train.py`. For a local GPU use `grad local up -d`, `grad run train.py --local --plan` and `grad run train.py --local`.
