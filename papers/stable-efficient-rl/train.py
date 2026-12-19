"""When is it safe to reward brevity?"""

from statistics import fmean

from training import DEFAULT_SAMPLING, centered, group_ppo, rl


def credit(group, budget):
    rewards = [t.reward for t in group]
    lengths = [max(1, sum(sum(s.weights) for s in t.segments)) for t in group]
    rate = fmean(rewards)
    penalty = 0.25 if rate >= 0.5 else 0
    return centered(
        [r * (1 - penalty * min(1, n / budget)) for r, n in zip(rewards, lengths)]
    )


def train(trainer, tasks, *, env, steps=4, sampling=DEFAULT_SAMPLING, enabled=True):
    def objective(groups):
        if not enabled:
            return group_ppo(groups)
        return group_ppo(groups, lambda group: credit(group, sampling.max_tokens))

    rl(trainer, env, tasks, steps, sampling, objective)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
