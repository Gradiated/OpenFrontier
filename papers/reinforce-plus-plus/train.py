"""REINFORCE++ with terminal rewards and no reference-model KL."""

from functools import partial
from statistics import fmean, pstdev

import grad
from grad.training import DEFAULT_SAMPLING, normalized_ppo, rl


def objective(groups, *, normalization):
    if normalization == "global":
        # A single batch can learn even if every prompt has just one answer.
        batch = grad.with_advantages(
            [[t for group in groups for t in group]], grad.advantages.GroupStd()
        )
    elif normalization == "group":
        batch = grad.with_advantages(groups, grad.advantages.GroupStd())
    elif normalization == "baseline":
        # Count every successful rollout once, regardless of how long it was.
        centered = []
        for group in groups:
            rewards = [float(t.reward or 0) for t in group if not t.failed]
            if len(rewards) >= 2:
                baseline = fmean(rewards)
                centered.extend(r - baseline for r in rewards)
        spread = pstdev(centered) if centered else 0
        if spread < 1e-6:
            return [], None

        def estimate(rewards):
            mean = fmean(rewards)
            return [(r - mean) / spread for r in rewards]

        batch = grad.with_advantages(groups, estimate, skip_zero_var=False)
    else:
        raise ValueError(f"Unknown normalization: {normalization}")
    return batch, normalized_ppo(batch) if batch else None


def train(
    trainer, tasks, *, env, steps=4, sampling=DEFAULT_SAMPLING, normalization="baseline"
):
    rl(
        trainer,
        env,
        tasks,
        steps,
        sampling,
        partial(objective, normalization=normalization),
    )


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"grpo": variants["grpo"], "with-baseline": variants["with-baseline"]}
    return run(
        train,
        runs=runs,
        name="reinforce-plus-plus",
        model="qwen/qwen3.5-2b",
        dataset="math-reasoning",
        environment="math-reasoning",
        group_size=4,
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
