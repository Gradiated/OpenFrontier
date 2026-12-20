<sub>2023 &nbsp; / &nbsp; PREFERENCE LEARNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# Safe RLHF

Josef Dai et al.

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2310.12773"><img src="../../docs/assets/safe-rlhf-arxiv.svg" alt="arXiv 2310.12773"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## When should the model give up a little utility?

If a policy keeps exceeding its cost allowance, the next update should care more about cost. A multiplier turns the size of that overshoot into pressure on the next decision.

## What the fork runs

A constrained two-action policy uses fixed helpfulness and privacy labels and an adaptive multiplier. The fork replaces separately trained reward and cost models with those labels.

**Try this.** Tighten the cost allowance and track the multiplier over several updates.

## Quickstart

From the root of an [OpenFrontier clone](https://github.com/Gradiated/OpenFrontier#quickstart), run `uv run verify.py safe-rlhf` to check the code with synthetic responses.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) to get a standalone training folder.

```sh
grad fork openfrontier/safe-rlhf && cd safe-rlhf
grad run train.py --plan
grad run train.py --check
```

Open [train.py](train.py) to change the method. Start with the synthetic [feedback tasks](../../datasets/feedback/train.jsonl) and replace them before drawing conclusions. The example uses Qwen3.5-2B and a short training budget. It does not reproduce the published scores.

Install [uv](https://docs.astral.sh/uv/) for the offline check. To run from Python with the fork’s dependencies, use `grad run train.py --check`. Review the budget in [train.py](train.py). For Cloud, run `grad login` once, then `grad run train.py`. For a local GPU use `grad local up -d`, `grad run train.py --local --plan` and `grad run train.py --local`.
