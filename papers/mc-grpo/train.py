"""Does a single outlier move the baseline?"""

from training import DEFAULT_SAMPLING, group_ppo, rl


def credit(group, budget):
    rewards = [t.reward for t in group]
    from statistics import median

    base = median(rewards)
    return [r - base for r in rewards]


def train(trainer, tasks, *, env, steps=4, sampling=DEFAULT_SAMPLING, enabled=True):
    def objective(groups):
        if not enabled:
            return group_ppo(groups)
        return group_ppo(groups, lambda group: credit(group, sampling.max_tokens))

    rl(trainer, env, tasks, steps, sampling, objective)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
