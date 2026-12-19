"""Can a correct answer be penalized for being long?"""

from statistics import fmean

import grad
from training import DEFAULT_SAMPLING, normalized_ppo, rl


def centered(values):
    mean = fmean(values)
    return [v - mean for v in values]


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
        batch = []
        for group in groups:
            valid = [t for t in group if not t.failed]
            if len(valid) < 2:
                continue
            advantages = (
                credit(valid, sampling.max_tokens)
                if enabled
                else centered([t.reward for t in valid])
            )
            for t, advantage in zip(valid, advantages, strict=True):
                if advantage:
                    batch.extend(grad.Datum.from_trajectory(t, advantage))
        return batch, normalized_ppo(batch) if batch else None

    rl(trainer, env, tasks, steps, sampling, objective)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
