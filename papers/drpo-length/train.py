"""Can a correct answer be penalized for being long?"""

from statistics import fmean

from training import DEFAULT_SAMPLING, centered, group_ppo, rl


def credit(group, budget):
    rewards = [t.reward for t in group]
    lengths = [max(1, sum(sum(s.weights) for s in t.segments)) for t in group]
    good = [n for n, r in zip(lengths, rewards) if r]
    target = fmean(good) if good else 0
    return [
        a + r * 0.25 * (target - n) / budget
        for a, r, n in zip(centered(rewards), rewards, lengths)
    ]


def train(trainer, tasks, *, env, steps=4, sampling=DEFAULT_SAMPLING, enabled=True):
    def objective(groups):
        if not enabled:
            return group_ppo(groups)
        return group_ppo(groups, lambda group: credit(group, sampling.max_tokens))

    rl(trainer, env, tasks, steps, sampling, objective)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
