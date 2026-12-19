"""REINFORCE++ with terminal rewards and no reference-model KL."""

from functools import partial
from statistics import fmean, pstdev

import grad
from training import DEFAULT_SAMPLING, normalized_ppo, rl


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


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
