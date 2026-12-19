"""Should a scattered set of answers move the policy as much as a consensus?"""

from training import DEFAULT_SAMPLING, centered, group_ppo, rl


def credit(group, budget):
    rewards = [t.reward for t in group]
    from collections import Counter
    from math import log

    counts = Counter(t.text.rsplit("boxed{", 1)[-1].strip("} .") for t in group)
    entropy = -sum((n / len(group)) * log(n / len(group)) for n in counts.values())
    return [a / (1 + entropy) for a in centered(rewards)]


def train(trainer, tasks, *, env, steps=4, sampling=DEFAULT_SAMPLING, enabled=True):
    def objective(groups):
        if not enabled:
            return group_ppo(groups)
        return group_ppo(groups, lambda group: credit(group, sampling.max_tokens))

    rl(trainer, env, tasks, steps, sampling, objective)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
