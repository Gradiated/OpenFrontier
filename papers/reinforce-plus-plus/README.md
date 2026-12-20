<sub>2025 &nbsp; / &nbsp; REINFORCEMENT LEARNING</sub>

# REINFORCE++

How much should one lucky answer count?

[![arXiv](https://img.shields.io/badge/arXiv-2501.03262-b31b1b)](https://arxiv.org/abs/2501.03262) · [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## One winner in a group of four

The model solves the first problem once in four tries. On the second problem it gets two right. A correct answer to the first earns a centered reward of 0.75. On the second it earns 0.5.

GRPO divides each number by the spread of rewards for its own question. Now the first answer is worth about 1.73 times as much as the second. With a shared denominator the ratio stays at 1.5.

In [the objective](train.py), `with-baseline` subtracts each question’s mean and scales the residuals across the batch. Even groups with four identical rewards contribute to that scale. The `grpo` run uses a separate scale for each question.

**Try a third run.** `grad run ablation.py --plan` adds `reinforce-plus-plus`, which standardizes rewards across the batch without first centering each question. It can still learn from a batch where every attempt at one question succeeds and every attempt at another fails.

## Quickstart

Run `uv run verify.py reinforce-plus-plus` in an OpenFrontier clone to check both the default comparison and the ablations with synthetic responses.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review [train.py](train.py) and [experiments.py](experiments.py) before running them. To try the version in a local OpenFrontier clone, run the fork command at its root with `--source .`.

```sh
grad fork openfrontier/reinforce-plus-plus && cd reinforce-plus-plus
grad run train.py --plan
grad run train.py --check
grad run train.py
```

The last command starts paid training. Import the held-out split once in the same workspace. Training and evaluation have separate spending caps.

```sh
grad datasets import benchmark math500
grad run benchmarks/math500/benchmark.py --latest --limit 2 --plan
grad run benchmarks/math500/benchmark.py --latest --limit 2 --wait
```

[Training environment](../../environments/math-reasoning/) · [math500](../../benchmarks/math500/) · [aime24](../../benchmarks/aime24/)

This study isolates normalization with binary terminal rewards, one PPO update per usable batch and no reference KL. All three variants use the same group size. The paper also studies single-sample training and other stabilization choices. Track skipped batches as well as mean reward. A model that solves every starter problem gives the two group-based variants nothing to learn from.
