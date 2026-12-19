"""Should a scattered set of answers move the policy as much as a consensus?"""

from statistics import fmean

import grad
from training import DEFAULT_SAMPLING, normalized_ppo, rl


def centered(values):
    mean = fmean(values)
    return [v - mean for v in values]


def credit(group, budget):
    rewards = [t.reward for t in group]
    from collections import Counter
    from math import log

    counts = Counter(t.text.rsplit("boxed{", 1)[-1].strip("} .") for t in group)
    entropy = -sum((n / len(group)) * log(n / len(group)) for n in counts.values())
    return [a / (1 + entropy) for a in centered(rewards)]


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
