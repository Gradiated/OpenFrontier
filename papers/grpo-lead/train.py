"""Which problems should receive the strongest pressure to shorten answers?"""

from statistics import fmean

from training import DEFAULT_SAMPLING, centered, group_ppo, rl


def credit(group, budget):
    rewards = [t.reward for t in group]
    lengths = [max(1, sum(sum(s.weights) for s in t.segments)) for t in group]
    rate = fmean(rewards)
    shaped = [
        r * (1 - 0.25 * rate * n / budget) - 0.25 * (t.finish_reason == "length")
        for r, n, t in zip(rewards, lengths, group)
    ]
    return [a * (2 - rate) for a in centered(shaped)]


def train(trainer, tasks, *, env, steps=4, sampling=DEFAULT_SAMPLING, enabled=True):
    def objective(groups):
        if not enabled:
            return group_ppo(groups)
        return group_ppo(groups, lambda group: credit(group, sampling.max_tokens))

    rl(trainer, env, tasks, steps, sampling, objective)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
